// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! In-process integration tests for GCS store, SQLite WAL index, and Axum routes.

use std::collections::BTreeMap;
use std::io::Read;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::{to_bytes, Body};
use axum::http::{header, Request, StatusCode};
use flate2::read::GzDecoder;
use percent_encoding::percent_decode_str;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tower_service::Service;
use url::Url;

use eyvan_tracker::api::{build_router, AppState};
use eyvan_tracker::format::{blob_key, encode_segment, SegmentName};
use eyvan_tracker::index::{RunScope, TrackingIndex};
use eyvan_tracker::store::{
    GcsAuthMode, GcsTrackingStore, LocalTrackingStore, StoreError, TrackingStore,
};

async fn send_req(
    router: &mut axum::Router,
    uri: &str,
    auth: Option<&str>,
    accept_gzip: bool,
) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let mut builder = Request::builder().method("GET").uri(uri);
    if let Some(a) = auth {
        builder = builder.header(header::AUTHORIZATION, a);
    }
    if accept_gzip {
        builder = builder.header(header::ACCEPT_ENCODING, "gzip");
    }
    let req = builder.body(Body::empty()).unwrap();
    let resp = router.call(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = to_bytes(resp.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap()
        .to_vec();
    (status, headers, body)
}

#[tokio::test]
async fn test_gcs_store_pagination_token_caching_redaction_and_size_limit() {
    let seg_name = SegmentName::new(1, 0, "bbbbbbbbbbbb".into(), 0)
        .unwrap()
        .filename();
    let mut objects = BTreeMap::new();
    objects.insert(
        format!("tracking/org/project/run/meta/{seg_name}"),
        encode_segment(&[
            json!({"op": "start", "t": 100.0, "name": "gcs-run", "owner": "alice@example.com", "visibility": "private", "workload_id": "wl-1"}),
        ])
        .unwrap(),
    );
    objects.insert(
        format!("tracking/org/project/run/scalars/{seg_name}"),
        encode_segment(&[json!({"step": 1, "t": 101.0, "v": {"loss": 0.5}})]).unwrap(),
    );
    objects.insert(
        "tracking/org/project/run/scalars/not-a-seg.txt".into(),
        b"hi".to_vec(),
    );
    objects.insert(
        "tracking-other/org/project/outside".into(),
        b"outside".to_vec(),
    );

    let objects = Arc::new(Mutex::new(objects));
    let metadata_calls = Arc::new(AtomicUsize::new(0));
    let fail_status = Arc::new(Mutex::new(None::<u16>));

    let objs_c = Arc::clone(&objects);
    let meta_c = Arc::clone(&metadata_calls);
    let fail_c = Arc::clone(&fail_status);
    let transport = Arc::new(
        move |_method: &str,
              raw_url: &str,
              headers: &[(String, String)],
              _body: Option<&[u8]>|
              -> Result<(u16, Vec<u8>), StoreError> {
            let parsed = Url::parse(raw_url).unwrap();
            if parsed.host_str() == Some("metadata.google.internal") {
                assert!(headers
                    .iter()
                    .any(|(k, v)| k == "Metadata-Flavor" && v == "Google"));
                meta_c.fetch_add(1, Ordering::SeqCst);
                let payload = serde_json::to_vec(
                    &json!({"access_token": "synthetic-meta-token", "expires_in": 3600}),
                )
                .unwrap();
                return Ok((200, payload));
            }
            assert!(headers
                .iter()
                .any(|(k, v)| k == "Authorization" && v == "Bearer synthetic-meta-token"));
            if let Some(code) = *fail_c.lock().unwrap() {
                return Ok((code, b"body with synthetic-meta-token".to_vec()));
            }
            let query: BTreeMap<String, String> = parsed
                .query_pairs()
                .map(|(k, v)| (k.into_owned(), v.into_owned()))
                .collect();
            if parsed.path().ends_with("/o") {
                let prefix = query.get("prefix").cloned().unwrap_or_default();
                let offset: usize = query
                    .get("pageToken")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let names: Vec<String> = objs_c
                    .lock()
                    .unwrap()
                    .keys()
                    .filter(|k| k.starts_with(&prefix))
                    .cloned()
                    .collect();
                let slice: Vec<Value> = names
                    .iter()
                    .skip(offset)
                    .take(2)
                    .map(|n| json!({"name": n}))
                    .collect();
                let mut page = json!({"items": slice});
                if offset + 2 < names.len() {
                    page["nextPageToken"] = json!((offset + 2).to_string());
                }
                return Ok((200, serde_json::to_vec(&page).unwrap()));
            }
            let raw_name = parsed.path().split_once("/o/").unwrap().1;
            let name = percent_decode_str(raw_name).decode_utf8().unwrap();
            match objs_c.lock().unwrap().get(name.as_ref()) {
                Some(bytes) => Ok((200, bytes.clone())),
                None => Ok((404, b"missing".to_vec())),
            }
        },
    );

    let gcs = GcsTrackingStore::with_endpoints(
        "gs://synthetic-bucket/tracking",
        "https://storage.googleapis.com".into(),
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token".into(),
        "https://oauth2.googleapis.com/token".into(),
        GcsAuthMode::Default,
    )
    .unwrap()
    .with_transport(transport);

    let listed = gcs.list("").await.unwrap();
    assert_eq!(listed.len(), 3);
    assert!(listed.iter().all(|k| !k.contains("outside")));
    // Metadata token cached across paginated list calls.
    assert_eq!(metadata_calls.load(Ordering::SeqCst), 1);

    let store = TrackingStore::Gcs(gcs.clone());
    let index = Arc::new(TrackingIndex::open(":memory:").unwrap());
    let scan = index.scan(&store).await.unwrap();
    assert_eq!(scan.ingested_segments, 2);
    assert_eq!(scan.errors, 0);

    // The in-memory index has only the writer connection. Reading headers must
    // not try to acquire its mutex again while the page holds the read guard.
    let mut router = build_router(AppState::new(store, index, None));
    let uri = "/api/v1/tracking/runs/run/samples?org_id=org&project_id=project&key=loss";
    let (status, headers, _) = send_req(&mut router, uri, None, false).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["x-eyvan-run-visibility"], "private");
    assert_eq!(headers["x-eyvan-run-owner"], "alice@example.com");

    // Verify 403 error message never leaks token.
    *fail_status.lock().unwrap() = Some(403);
    let err = gcs.list("").await.unwrap_err().to_string();
    assert!(err.contains("403"));
    assert!(!err.contains("synthetic-meta-token"));
    *fail_status.lock().unwrap() = None;

    // Verify 302 redirect status returns Io error without following.
    *fail_status.lock().unwrap() = Some(302);
    let redir = gcs
        .get(&format!("org/project/run/meta/{seg_name}"))
        .await
        .unwrap_err()
        .to_string();
    assert!(redir.contains("302"));
    *fail_status.lock().unwrap() = None;

    // Verify 404 -> NotFound and size ceiling -> SizeLimit.
    assert!(matches!(
        gcs.get("org/project/run/meta/missing").await,
        Err(StoreError::NotFound)
    ));
    assert!(matches!(
        gcs.get_bounded(&format!("org/project/run/meta/{seg_name}"), 2)
            .await,
        Err(StoreError::SizeLimit)
    ));
}

#[tokio::test]
async fn delayed_private_start_is_visible_without_local_scan_invalidation() {
    let dir = std::env::temp_dir().join(format!("eyvan-tracker-late-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let root = dir.join("store");
    let run = root.join("org/project/run");
    std::fs::create_dir_all(run.join("scalars")).unwrap();
    let seg = SegmentName::new(1, 0, "bbbbbbbbbbbb".into(), 0)
        .unwrap()
        .filename();
    std::fs::write(
        run.join("scalars").join(&seg),
        encode_segment(&[json!({"step":1, "t":2.0, "v":{"loss":0.25}})]).unwrap(),
    )
    .unwrap();
    let store = TrackingStore::Local(LocalTrackingStore::new(&root).unwrap());
    let path = dir.join("index.sqlite3");
    let reader = Arc::new(TrackingIndex::open_with_pool_size(&path, 1).unwrap());
    let writer = Arc::new(TrackingIndex::open(&path).unwrap());
    assert_eq!(writer.scan(&store).await.unwrap().ingested_segments, 1);
    let mut router = build_router(AppState::new(store.clone(), Arc::clone(&reader), None));
    let scope = RunScope("org", "project", "run");
    let access = || reader.run_access_metadata(scope).unwrap().unwrap();
    assert_eq!(access().visibility, "team");
    let uri = "/api/v1/tracking/runs/run/samples?org_id=org&project_id=project&key=loss";
    let (status, headers, before) = send_req(&mut router, uri, None, false).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["x-eyvan-run-visibility"], "team");

    // A commit is observable before (or without) any scan-completion callback
    // on the reader. A metadata-only segment does not change scalar revision.
    std::fs::create_dir(run.join("meta")).unwrap();
    std::fs::write(
        run.join("meta").join(seg),
        encode_segment(&[json!({
            "op": "start", "t": 1.0, "owner": "alice smith",
            "visibility": "private", "workload_id": "wl/42"
        })])
        .unwrap(),
    )
    .unwrap();
    assert_eq!(writer.scan(&store).await.unwrap().ingested_segments, 1);
    let (status, headers, after) = send_req(&mut router, uri, None, false).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(after, before);
    assert_eq!(headers["x-eyvan-run-visibility"], "private");
    assert_eq!(headers["x-eyvan-run-owner"], "alice%20smith");
    assert_eq!(headers["x-eyvan-workload-id"], "wl%2F42");
    assert_eq!(access().visibility, "private");

    // Missing metadata is supported; an unreadable start must not become team-visible.
    for payload in ["{", "[]"] {
        let changed = rusqlite::Connection::open(&path)
            .unwrap()
            .execute("UPDATE metadata SET payload=?1 WHERE op='start'", [payload])
            .unwrap();
        assert_eq!(changed, 1);
        for endpoint in [
            uri,
            "/api/v1/tracking/runs/run?org_id=org&project_id=project",
            "/api/v1/tracking/runs?org_id=org&project_id=project",
        ] {
            let (status, headers, body) = send_req(&mut router, endpoint, None, false).await;
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
            assert!(!headers
                .keys()
                .any(|key| key.as_str().starts_with("x-eyvan-")));
            let error: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(error, json!({"detail": "Tracking index query failed"}));
        }
    }

    // A readable page is not a successful response if access lookup fails.
    rusqlite::Connection::open(&path)
        .unwrap()
        .execute_batch("ALTER TABLE metadata RENAME TO unavailable_metadata")
        .unwrap();
    assert!(reader.samples(scope, "loss", 1, 0).unwrap().is_some());
    let (status, headers, body) = send_req(&mut router, uri, None, false).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!headers.contains_key("x-eyvan-run-visibility"));
    let error: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(error["detail"], "Tracking index query failed");
    assert!(error.get("samples").is_none());
    drop((router, writer, reader));
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn test_all_routes_auth_headers_gzip_and_blobs() {
    let dir =
        std::env::temp_dir().join(format!("eyvan-tracker-api-int-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store_dir = dir.join("store");
    let db_path = dir.join("index.sqlite3");

    let blob_bytes = b"real png bytes".to_vec();
    let digest = {
        let d = Sha256::digest(&blob_bytes);
        d.iter().map(|b| format!("{b:02x}")).collect::<String>()
    };
    let blob_ref = json!({
        "sha256": digest,
        "content_type": "image/png",
        "bytes": blob_bytes.len(),
    });
    let seg_name = SegmentName::new(1, 0, "bbbbbbbbbbbb".into(), 0)
        .unwrap()
        .filename();
    let write_seg = |stream: &str, recs: Vec<Value>| {
        let p = store_dir.join("org/project/run").join(stream);
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join(&seg_name), encode_segment(&recs).unwrap()).unwrap();
    };
    let blob_rel = blob_key("run", &digest).unwrap();
    let blob_path = store_dir.join("org/project").join(blob_rel);
    std::fs::create_dir_all(blob_path.parent().unwrap()).unwrap();
    std::fs::write(&blob_path, &blob_bytes).unwrap();

    write_seg(
        "meta",
        vec![
            json!({"op": "start", "t": 100.0, "name": "full-run", "owner": "alice smith", "visibility": "private", "workload_id": "wl/42"}),
            json!({"op": "config", "t": 101.0, "config": {"blob_pad": "x".repeat(2048)}}),
        ],
    );
    write_seg(
        "scalars",
        vec![json!({"step": 1, "t": 102.0, "v": {"loss": 0.25}, "x": {"frames": 10}}); 51],
    );
    write_seg(
        "hist",
        vec![json!({
            "key": "adv", "step": 1, "t": 103.0, "edges": [0.0, 1.0, 2.0], "counts": [2, 4],
            "n": 6, "under": 0, "over": 0, "nonfinite": 0, "min": 0.0, "max": 2.0, "mean": 1.0, "std": 0.5, "x": {}
        })],
    );
    write_seg(
        "episodes",
        vec![json!({
            "t": 104.0, "step": 1, "ret": 10.0, "length": 5, "success": true, "kind": "train",
            "actor": "actor 2", "env": "Pong", "seed": 1, "policy_version": 1, "learner_version": 3,
            "checkpoint": null, "x": {}, "extra": {}
        })],
    );
    write_seg(
        "rollouts",
        vec![json!({
            "t": 105.0, "step": 1, "episode_id": "ep1", "actor": "actor 2", "env": "Pong", "kind": "train",
            "policy_version": 1, "length": 2, "tracks": {"reward": [1.0, 2.0]}, "actions": [0, 1],
            "action_names": null, "ret": 3.0, "video": blob_ref, "fps": 24.0, "x": {}
        })],
    );
    write_seg(
        "completions",
        vec![json!({
            "t": 106.0, "step": 1, "group": "g1", "prompt": "What is 2+2?", "answer": "4",
            "policy_version": 1, "responses": [{
                "text": "4", "rewards": {"acc": 1.0}, "reward": 1.0, "advantage": 0.0,
                "tokens": 2, "kl": 0.01, "truncated": false
            }]
        })],
    );
    write_seg(
        "tables",
        vec![
            json!({"t": 107.0, "step": 1, "key": "cases", "columns": ["img"], "rows": [[blob_ref]]}),
        ],
    );
    write_seg(
        "media",
        vec![json!({"t": 108.0, "step": 1, "key": "frame", "caption": "cap", "blob": blob_ref})],
    );

    let store = TrackingStore::Local(LocalTrackingStore::new(&store_dir).unwrap());
    let index = Arc::new(TrackingIndex::open(&db_path).unwrap());
    let scan = index.scan(&store).await.unwrap();
    assert_eq!(scan.ingested_segments, 8);
    assert_eq!(scan.errors, 0);

    let mut router = build_router(AppState::new(
        store,
        Arc::clone(&index),
        Some("synthetic-secret".into()),
    ));
    let auth = Some("Bearer synthetic-secret");
    let scope = "org_id=org&project_id=project";
    let item_id = "a1-r0-bbbbbbbbbbbb-0-0";

    // 1. Health is unauthenticated
    let (st, _, body) = send_req(&mut router, "/api/v1/tracking/health", None, false).await;
    assert_eq!(st, StatusCode::OK);
    let health_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(health_json["status"], "ok");
    assert_eq!(health_json["service"], "eyvan-tracker");
    assert_eq!(health_json["indexed_segments"], 8);

    // 2. Auth rejects missing/wrong tokens without leaking secret
    let (st, headers, body) = send_req(
        &mut router,
        &format!("/api/v1/tracking/runs?{scope}"),
        Some("Bearer wrong"),
        false,
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    assert_eq!(headers.get(header::WWW_AUTHENTICATE).unwrap(), "Bearer");
    assert!(!String::from_utf8_lossy(&body).contains("synthetic-secret"));

    // 3. All authenticated routes return 200 + X-Eyvan-* headers on /runs/{run_id}*
    let routes = [
        format!("/api/v1/tracking/runs?{scope}"),
        format!("/api/v1/tracking/runs/run?{scope}"),
        format!("/api/v1/tracking/runs/run/series?{scope}&key=loss"),
        format!("/api/v1/tracking/runs/run/samples?{scope}&key=loss"),
        format!("/api/v1/tracking/runs/run/histograms?{scope}&key=adv"),
        format!("/api/v1/tracking/runs/run/episodes?{scope}"),
        format!("/api/v1/tracking/runs/run/episodes/curve?{scope}"),
        format!("/api/v1/tracking/runs/run/episodes/breakdown?{scope}"),
        format!("/api/v1/tracking/runs/run/rollouts?{scope}"),
        format!("/api/v1/tracking/runs/run/rollouts/{item_id}?{scope}"),
        format!("/api/v1/tracking/runs/run/completions?{scope}"),
        format!("/api/v1/tracking/runs/run/completions/stats?{scope}"),
        format!("/api/v1/tracking/runs/run/completions/{item_id}?{scope}"),
        format!("/api/v1/tracking/runs/run/tables?{scope}"),
        format!("/api/v1/tracking/runs/run/media?{scope}"),
        format!("/api/v1/tracking/runs/run/blobs/{digest}?{scope}"),
    ];
    for uri in &routes {
        let (st, headers, _) = send_req(&mut router, uri, auth, false).await;
        assert_eq!(st, StatusCode::OK, "failed route {uri}");
        if uri.contains("/runs/run") {
            assert_eq!(headers.get("x-eyvan-run-visibility").unwrap(), "private");
            assert_eq!(headers.get("x-eyvan-run-owner").unwrap(), "alice%20smith");
            assert_eq!(headers.get("x-eyvan-workload-id").unwrap(), "wl%2F42");
        }
    }

    let samples = format!("/api/v1/tracking/runs/run/samples?{scope}");
    let uri = format!("{samples}&key=loss");
    let (st, _, _) = send_req(&mut router, &uri, None, false).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    let (st, _, body) = send_req(&mut router, &uri, auth, false).await;
    assert_eq!(st, StatusCode::OK);
    let page: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(page["samples"].as_array().unwrap().len(), 50);
    assert_eq!(page["offset"], 0);
    assert_eq!(page["has_more"], true);
    for query in [
        "",
        "&key=",
        "&key=bad%20key",
        "&key=loss&key=loss",
        "&key=loss&limit=0",
        "&key=loss&limit=101",
        "&key=loss&limit=1.5",
        "&key=loss&limit=%2B1",
        "&key=loss&limit=%D9%A1",
        "&key=loss&offset=%2B1",
        "&key=loss&offset=-1",
        "&key=loss&offset=9007199254740992",
        "&key=loss&offset=1.0",
        "&key=loss&rank=0",
        "&key=loss&revision=abc",
    ] {
        let (st, _, _) = send_req(&mut router, &format!("{samples}{query}"), auth, false).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{query}");
    }
    let (st, headers, _) = send_req(&mut router, &uri.replace("=org", "=other"), auth, false).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert!(!headers.contains_key("x-eyvan-run-visibility"));

    // 4. Blob security headers + content
    let (st, headers, body) = send_req(
        &mut router,
        &format!("/api/v1/tracking/runs/run/blobs/{digest}?{scope}"),
        auth,
        false,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body, blob_bytes);
    assert_eq!(headers.get(header::CONTENT_TYPE).unwrap(), "image/png");
    assert_eq!(
        headers.get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
        "nosniff"
    );
    assert_eq!(
        headers.get(header::CONTENT_SECURITY_POLICY).unwrap(),
        "default-src 'none'; sandbox"
    );
    assert_eq!(
        headers.get(header::CACHE_CONTROL).unwrap(),
        "private, max-age=31536000, immutable"
    );
    assert_eq!(headers.get(header::CONTENT_DISPOSITION).unwrap(), "inline");

    // 5. Gzip response compression kicks in on payloads >= 1024 bytes
    let (st, headers, gz_body) = send_req(
        &mut router,
        &format!("/api/v1/tracking/runs/run?{scope}"),
        auth,
        true,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(headers.get(header::CONTENT_ENCODING).unwrap(), "gzip");
    let mut dec = GzDecoder::new(&gz_body[..]);
    let mut inflated = String::new();
    dec.read_to_string(&mut inflated).unwrap();
    let parsed: Value = serde_json::from_str(&inflated).unwrap();
    assert_eq!(parsed["name"], "full-run");

    // 6. Tampered blob -> 500 integrity error without leaking tampered bytes
    std::fs::write(&blob_path, b"tampered!").unwrap();
    let (st, _, body) = send_req(
        &mut router,
        &format!("/api/v1/tracking/runs/run/blobs/{digest}?{scope}"),
        auth,
        false,
    )
    .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    let err_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(err_json["detail"], "blob integrity check failed");

    index.close();
    let _ = std::fs::remove_dir_all(&dir);
}
