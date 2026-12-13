// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! CLI entrypoint for `eyvan-tracker`.
//!
//! Compatible with `eyvan.track.tracker.cli` flags (`--store`, `--db`, `--host`,
//! `--port`, `--scan-interval`, `--log-level`) plus `--token` / `--token-file`
//! and pre-existing `EYVAN_TRACKER_TOKEN` environment fallback.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, ValueEnum};
use eyvan_common::path::expand_tilde;
use eyvan_common::signal::shutdown_signal;
use tokio::net::TcpListener;
use tokio::sync::watch;

use eyvan_tracker::api::{build_router, AppState};
use eyvan_tracker::index::TrackingIndex;
use eyvan_tracker::store::TrackingStore;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum LogLevel {
    Critical,
    Error,
    Warning,
    Info,
    Debug,
    Trace,
}

#[derive(Parser)]
#[command(
    name = "eyvan-tracker",
    version,
    about = "Index Eyvan run segments and serve the tracking API"
)]
struct Args {
    /// Tracking store root (gs://, file:// or local path)
    #[arg(long)]
    store: String,
    /// Rebuildable SQLite index path
    #[arg(long, default_value = "~/.eyvan/tracker/index.sqlite3")]
    db: PathBuf,
    /// Bind host address
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Bind TCP port (1-65535)
    #[arg(long, default_value_t = 8095)]
    port: u16,
    /// Store scan interval in seconds
    #[arg(long, default_value_t = 5.0)]
    scan_interval: f64,
    /// Optional bearer token for authenticated endpoints
    #[arg(long)]
    token: Option<String>,
    /// Optional file containing the bearer token (trimmed)
    #[arg(long)]
    token_file: Option<PathBuf>,
    /// Logging verbosity
    #[arg(long, value_enum, default_value_t = LogLevel::Info)]
    log_level: LogLevel,
    /// Run a single store scan and exit without starting the HTTP server
    #[arg(long, default_value_t = false)]
    scan_once: bool,
}

fn resolve_token(args: &Args) -> Result<Option<String>, &'static str> {
    if let Some(ref raw) = args.token {
        let trimmed = raw.trim();
        return Ok((!trimmed.is_empty()).then(|| trimmed.to_owned()));
    }
    if let Some(ref path) = args.token_file {
        let content = std::fs::read_to_string(expand_tilde(&path.to_string_lossy()))
            .map_err(|_| "failed to read tracker token file")?;
        let trimmed = content.trim();
        if trimmed.is_empty() || trimmed.len() > 4096 || trimmed.chars().any(char::is_whitespace) {
            return Err("tracker token file is invalid");
        }
        return Ok(Some(trimmed.to_owned()));
    }
    Ok(std::env::var("EYVAN_TRACKER_TOKEN")
        .ok()
        .filter(|t| !t.is_empty()))
}

fn fail(code: u8, msg: &str) -> ExitCode {
    eprintln!("error: {msg}");
    ExitCode::from(code)
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = Args::parse();
    if args.port == 0 {
        return fail(2, "--port must be between 1 and 65535");
    }
    if !args.scan_interval.is_finite() || args.scan_interval <= 0.0 {
        return fail(2, "--scan-interval must be finite and positive");
    }
    let Ok(store) = TrackingStore::from_uri(&args.store) else {
        return fail(
            2,
            "--store must be a valid gs://, file:// or local tracking root",
        );
    };
    let token = match resolve_token(&args) {
        Ok(t) => t,
        Err(msg) => return fail(2, msg),
    };
    let Ok(index) = TrackingIndex::open(&args.db).map(Arc::new) else {
        return fail(1, "could not open tracking index database");
    };

    // Initial scan before serving (non-fatal on store outage, matching Python lifespan).
    match index.scan(&store).await {
        Ok(res) if args.scan_once => {
            println!(
                "{{\"ingested_segments\":{},\"indexed_segments\":{},\"errors\":{},\"last_scan_at\":{}}}",
                res.ingested_segments, res.indexed_segments, res.errors, res.last_scan_at
            );
            index.close();
            return ExitCode::SUCCESS;
        }
        Ok(_) => {}
        Err(_) => {
            eprintln!(
                "warning: Tracking store scan failed; check store access and tracker configuration"
            );
            if args.scan_once {
                index.close();
                return ExitCode::from(1);
            }
        }
    }

    let addr: SocketAddr = match format!("{}:{}", args.host, args.port).parse() {
        Ok(a) => a,
        Err(_) => match tokio::net::lookup_host((args.host.as_str(), args.port))
            .await
            .ok()
            .and_then(|mut it| it.next())
        {
            Some(a) => a,
            None => {
                index.close();
                return fail(2, "could not resolve bind host");
            }
        },
    };
    let Ok(listener) = TcpListener::bind(addr).await else {
        index.close();
        return fail(1, &format!("failed to bind tracker listener on {addr}"));
    };

    let (stop_tx, mut stop_rx) = watch::channel(false);
    let scan_index = Arc::clone(&index);
    let scan_store = store.clone();
    let interval = Duration::from_secs_f64(args.scan_interval);
    let scan_task = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = stop_rx.changed() => if *stop_rx.borrow() { break; },
                _ = tokio::time::sleep(interval) => {
                    if scan_index.scan(&scan_store).await.is_err() {
                        eprintln!("warning: Tracking store scan failed; check store access and tracker configuration");
                    }
                }
            }
        }
    });

    let app = build_router(AppState::new(store, Arc::clone(&index), token));
    let shutdown_tx = stop_tx.clone();
    let server_res = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            let _ = shutdown_tx.send(true);
        })
        .await;

    let _ = stop_tx.send(true);
    let _ = scan_task.await;
    index.close();

    match server_res {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => fail(1, "tracker HTTP server terminated unexpectedly"),
    }
}
