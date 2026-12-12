// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `eyvan-gateway`: Standalone Rust managed-inference HTTP/SSE reverse proxy
//! and prefix-cache locality router for Eyvan.

pub mod cli;
pub mod eval;
pub mod metrics;
pub mod proxy;
pub mod router;
pub mod ssrf;
pub mod state;
pub mod sync;

use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{info, warn};

use crate::cli::GatewayArgs;
use crate::proxy::build_router;
use crate::state::{GatewayConfig, GatewaySnapshot, GatewayState};
use crate::sync::{spawn_background_tasks, sync_snapshot_once, ControlPlaneClient};

/// Construct a configured [`GatewayState`] from CLI arguments.
pub fn build_state_from_args(
    args: &GatewayArgs,
) -> Result<Arc<GatewayState>, Box<dyn std::error::Error>> {
    let token = args.resolve_internal_token()?;
    let cp_client = match (&args.control_plane_url, token) {
        (Some(url), Some(tok)) => Some(ControlPlaneClient::new(url.clone(), tok)?),
        (Some(_), None) => {
            return Err(
                "`--control-plane-url` requires `--internal-token` or `--internal-token-file`"
                    .into(),
            );
        }
        (None, _) => None,
    };

    let config = GatewayConfig {
        gateway_id: args.gateway_id.clone(),
        allow_loopback_upstreams: args.allow_loopback_upstreams,
        wake_poll_interval: Duration::from_millis(args.wake_poll_interval_ms.max(10)),
        snapshot_poll_interval: Duration::from_millis(args.snapshot_poll_interval_ms.max(25)),
        activity_flush_interval: Duration::from_secs(
            args.activity_flush_interval_secs.clamp(1, 300),
        ),
        max_body_bytes: args.max_body_bytes.max(1024),
    };

    let state = Arc::new(GatewayState::new(config, cp_client));

    if let Some(ref snap_path) = args.static_snapshot_file {
        let raw = std::fs::read_to_string(snap_path)?;
        let snap: GatewaySnapshot = serde_json::from_str(&raw)?;
        state.apply_snapshot(snap);
    }

    Ok(state)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

/// Run the HTTP/SSE proxy server until SIGINT/SIGTERM, cleanly flushing activity on exit.
pub async fn run_server(args: GatewayArgs) -> Result<(), Box<dyn std::error::Error>> {
    let state = build_state_from_args(&args)?;

    // Attempt an initial snapshot sync before accepting client traffic.
    if state.control_plane.is_some() {
        if let Err(err) = sync_snapshot_once(&state).await {
            warn!(error = %err, "initial snapshot sync failed; continuing with background polling");
        }
    }

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let bg_handles = spawn_background_tasks(Arc::clone(&state), shutdown_rx);

    let app = build_router(Arc::clone(&state));
    let listener = TcpListener::bind(args.listen).await?;
    let bound = listener.local_addr()?;
    info!(listen = %bound, "eyvan-gateway listening");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    let _ = shutdown_tx.send(true);
    for handle in bg_handles {
        let _ = handle.await;
    }
    Ok(())
}
