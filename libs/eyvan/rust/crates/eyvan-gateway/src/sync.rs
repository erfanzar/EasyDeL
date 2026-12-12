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

use reqwest::StatusCode;
use serde::Deserialize;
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
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(15))
            .build()?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            internal_token,
            client,
        })
    }

    pub async fn fetch_snapshot(
        &self,
        since_revision: Option<u64>,
    ) -> Result<SnapshotPollOutcome, String> {
        let url = match since_revision {
            Some(rev) if rev > 0 => format!(
                "{}/api/v1/internal/gateway/snapshot?since_revision={rev}",
                self.base_url
            ),
            _ => format!("{}/api/v1/internal/gateway/snapshot", self.base_url),
        };
        let resp = self
            .client
            .get(&url)
            .bearer_auth(&self.internal_token)
            .send()
            .await
            .map_err(|e| format!("snapshot request failed: {e}"))?;

        if resp.status() == StatusCode::NOT_MODIFIED {
            return Ok(SnapshotPollOutcome::Unchanged);
        }
        if !resp.status().is_success() {
            return Err(format!(
                "snapshot endpoint returned HTTP {}",
                resp.status().as_u16()
            ));
        }
        let snap: GatewaySnapshot = resp
            .json()
            .await
            .map_err(|e| format!("failed decoding snapshot JSON: {e}"))?;
        if snap.unchanged {
            return Ok(SnapshotPollOutcome::Unchanged);
        }
        Ok(SnapshotPollOutcome::Updated(snap))
    }

    pub async fn wake_deployment(&self, deployment_id: &str) -> Result<WakeResponse, String> {
        let url = format!(
            "{}/api/v1/internal/gateway/deployments/{}/wake",
            self.base_url, deployment_id
        );
        let resp = self
            .client
            .post(&url)
            .bearer_auth(&self.internal_token)
            .send()
            .await
            .map_err(|e| format!("wake RPC failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "wake endpoint returned HTTP {}",
                resp.status().as_u16()
            ));
        }
        resp.json::<WakeResponse>()
            .await
            .map_err(|e| format!("failed decoding wake response: {e}"))
    }

    pub async fn flush_activity(&self, payload: &ActivityBatchPayload) -> Result<(), String> {
        let url = format!("{}/api/v1/internal/gateway/activity", self.base_url);
        let resp = self
            .client
            .post(&url)
            .bearer_auth(&self.internal_token)
            .json(payload)
            .send()
            .await
            .map_err(|e| format!("activity flush failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "activity endpoint returned HTTP {}",
                resp.status().as_u16()
            ));
        }
        Ok(())
    }
}

/// Pull one snapshot from the control plane and apply it to `state` if updated.
pub async fn sync_snapshot_once(state: &GatewayState) -> Result<bool, String> {
    let Some(ref cp) = state.control_plane else {
        return Ok(false);
    };
    let cur_rev = state.current_revision();
    let since = if cur_rev == 0 { None } else { Some(cur_rev) };
    match cp.fetch_snapshot(since).await? {
        SnapshotPollOutcome::Unchanged => Ok(false),
        SnapshotPollOutcome::Updated(snap) => {
            state.apply_snapshot(snap);
            Ok(true)
        }
    }
}

/// Flush any buffered deployment/replica activity to the control plane.
pub async fn flush_activity_once(state: &GatewayState) -> Result<bool, String> {
    let Some(ref cp) = state.control_plane else {
        return Ok(false);
    };
    let Some(batch) = state.take_activity_batch() else {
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

    let mut handles = Vec::with_capacity(2);

    // 1. Background routing snapshot poller.
    {
        let st = Arc::clone(&state);
        let mut rx = shutdown_rx.clone();
        let interval = st
            .config
            .snapshot_poll_interval
            .max(Duration::from_millis(25));
        handles.push(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        match sync_snapshot_once(&st).await {
                            Ok(true) => debug!(revision = st.current_revision(), "applied gateway routing snapshot"),
                            Ok(false) => {}
                            Err(err) => warn!(error = %err, "gateway snapshot poll failed"),
                        }
                    }
                    _ = rx.changed() => {
                        if *rx.borrow() {
                            break;
                        }
                    }
                }
            }
        }));
    }

    // 2. Background batched activity flusher (every 15-30s + final flush on shutdown).
    {
        let st = Arc::clone(&state);
        let mut rx = shutdown_rx;
        let interval = st
            .config
            .activity_flush_interval
            .clamp(Duration::from_secs(1), Duration::from_secs(300));
        handles.push(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            // Skip immediate tick at t=0 so the first flush happens after the first window.
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        if let Err(err) = flush_activity_once(&st).await {
                            warn!(error = %err, "gateway activity flush failed");
                        }
                    }
                    _ = rx.changed() => {
                        if *rx.borrow() {
                            if let Err(err) = flush_activity_once(&st).await {
                                warn!(error = %err, "final gateway activity flush failed");
                            }
                            break;
                        }
                    }
                }
            }
        }));
    }

    handles
}
