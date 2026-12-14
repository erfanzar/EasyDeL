// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Control-plane synchronization client and background loops:
//! - Periodic routing snapshot polling (`GET /api/v1/internal/gateway/snapshot?since_revision=N`)
//! - Scale-from-zero wake RPC (`POST /api/v1/internal/gateway/deployments/{id}/wake`)
//! - Batched activity flushing (`POST /api/v1/internal/gateway/activity`)

use std::sync::Arc;
use std::time::Duration;

use eyvan_common::http::build_direct_http_client;
use reqwest::{Method, Response, StatusCode};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tracing::{debug, warn};

use crate::state::{ActivityBatchPayload, GatewaySnapshot, GatewayState};

/// Outcome of polling the control-plane snapshot endpoint.
#[derive(Debug)]
pub enum SnapshotPollOutcome {
    Unchanged,
    Updated(GatewaySnapshot),
}

/// Response returned by `POST /api/v1/internal/gateway/deployments/{id}/wake`.
#[derive(Debug, Clone, Deserialize)]
pub struct WakeResponse {
    pub deployment_id: String,
    pub state: String,
    pub desired_replicas: i64,
}

/// HTTP client talking to the Python control plane's internal gateway endpoints.
#[derive(Clone)]
pub struct ControlPlaneClient {
    base_url: String,
    internal_token: String,
    client: reqwest::Client,
}

impl ControlPlaneClient {
    pub fn new(base_url: String, internal_token: String) -> Result<Self, reqwest::Error> {
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            internal_token,
            client: build_direct_http_client(
                Some(Duration::from_secs(5)),
                Some(Duration::from_secs(15)),
            )?,
        })
    }

    async fn send_ok<B: Serialize>(
        &self,
        method: Method,
        path: &str,
        body: Option<&B>,
        label: &str,
        allow_304: bool,
    ) -> Result<Option<Response>, String> {
        let mut req = self
            .client
            .request(method, format!("{}{path}", self.base_url))
            .bearer_auth(&self.internal_token);
        if let Some(b) = body {
            req = req.json(b);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("{label} failed: {e}"))?;
        if allow_304 && resp.status() == StatusCode::NOT_MODIFIED {
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(format!("{label} returned HTTP {}", resp.status().as_u16()));
        }
        Ok(Some(resp))
    }

    pub async fn fetch_snapshot(
        &self,
        since_revision: Option<u64>,
    ) -> Result<SnapshotPollOutcome, String> {
        let path = match since_revision {
            Some(rev) if rev > 0 => {
                format!("/api/v1/internal/gateway/snapshot?since_revision={rev}")
            }
            _ => "/api/v1/internal/gateway/snapshot".to_string(),
        };
        let Some(resp) = self
            .send_ok::<()>(Method::GET, &path, None, "snapshot request", true)
            .await?
        else {
            return Ok(SnapshotPollOutcome::Unchanged);
        };
        let snap: GatewaySnapshot = resp
            .json()
            .await
            .map_err(|e| format!("failed decoding snapshot JSON: {e}"))?;
        Ok(if snap.unchanged {
            SnapshotPollOutcome::Unchanged
        } else {
            SnapshotPollOutcome::Updated(snap)
        })
    }

    pub async fn wake_deployment(&self, deployment_id: &str) -> Result<WakeResponse, String> {
        let path = format!("/api/v1/internal/gateway/deployments/{deployment_id}/wake");
        let resp = self
            .send_ok::<()>(Method::POST, &path, None, "wake RPC", false)
            .await?
            .expect("non-304");
        resp.json()
            .await
            .map_err(|e| format!("failed decoding wake response: {e}"))
    }

    pub async fn flush_activity(&self, payload: &ActivityBatchPayload) -> Result<(), String> {
        let _ = self
            .send_ok(
                Method::POST,
                "/api/v1/internal/gateway/activity",
                Some(payload),
                "activity flush",
                false,
            )
            .await?;
        Ok(())
    }
}

/// Pull one snapshot from the control plane and apply it to `state` if updated.
pub async fn sync_snapshot_once(state: &GatewayState) -> Result<bool, String> {
    let Some(ref cp) = state.control_plane else {
        return Ok(false);
    };
    let rev = state.current_revision();
    match cp.fetch_snapshot((rev > 0).then_some(rev)).await? {
        SnapshotPollOutcome::Unchanged => Ok(false),
        SnapshotPollOutcome::Updated(snap) => {
            state.apply_snapshot(snap);
            Ok(true)
        }
    }
}

/// Flush any buffered deployment/replica activity to the control plane.
pub async fn flush_activity_once(state: &GatewayState) -> Result<bool, String> {
    let (Some(ref cp), Some(batch)) = (&state.control_plane, state.take_activity_batch()) else {
        return Ok(false);
    };
    cp.flush_activity(&batch).await?;
    Ok(true)
}

/// Spawn the background snapshot poller and periodic activity flusher tasks.
pub fn spawn_background_tasks(
    state: Arc<GatewayState>,
    shutdown_rx: watch::Receiver<bool>,
) -> Vec<JoinHandle<()>> {
    if state.control_plane.is_none() {
        return Vec::new();
    }
    let st_poll = Arc::clone(&state);
    let mut rx_poll = shutdown_rx.clone();
    let poll_iv = st_poll
        .config
        .snapshot_poll_interval
        .max(Duration::from_millis(25));
    let poll_handle = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(poll_iv);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = ticker.tick() => match sync_snapshot_once(&st_poll).await {
                    Ok(true) => debug!(revision = st_poll.current_revision(), "applied gateway routing snapshot"),
                    Ok(false) => {}
                    Err(err) => warn!(error = %err, "gateway snapshot poll failed"),
                },
                _ = rx_poll.changed() => if *rx_poll.borrow() { break; },
            }
        }
    });

    let mut rx_flush = shutdown_rx;
    let flush_iv = state
        .config
        .activity_flush_interval
        .clamp(Duration::from_secs(1), Duration::from_secs(300));
    let flush_handle = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(flush_iv);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await;
        loop {
            tokio::select! {
                _ = ticker.tick() => if let Err(err) = flush_activity_once(&state).await {
                    warn!(error = %err, "gateway activity flush failed");
                },
                _ = rx_flush.changed() => if *rx_flush.borrow() {
                    if let Err(err) = flush_activity_once(&state).await {
                        warn!(error = %err, "final gateway activity flush failed");
                    }
                    break;
                },
            }
        }
    });

    vec![poll_handle, flush_handle]
}
