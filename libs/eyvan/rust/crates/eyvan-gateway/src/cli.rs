// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Command-line interface for `eyvan-gateway`.
//!
//! All configuration is supplied via explicit CLI flags or files — never via
//! ad-hoc `os.environ` knobs.

use std::net::SocketAddr;
use std::path::PathBuf;

use clap::Parser;

/// Standalone Rust managed-inference reverse proxy and prefix-locality router for Eyvan.
#[derive(Debug, Clone, Parser)]
#[command(name = "eyvan-gateway", version, about)]
pub struct GatewayArgs {
    /// Address and port to bind the HTTP data plane (e.g. 127.0.0.1:8081 or 0.0.0.0:8081).
    #[arg(long, default_value = "127.0.0.1:8081")]
    pub listen: SocketAddr,

    /// Base URL of the Eyvan Python control plane (e.g. http://127.0.0.1:8000).
    #[arg(long)]
    pub control_plane_url: Option<String>,

    /// Shared bearer secret authenticating calls to `/api/v1/internal/gateway/*`.
    #[arg(long)]
    pub internal_token: Option<String>,

    /// Path to a file containing the shared internal bearer token (whitespace trimmed).
    #[arg(long)]
    pub internal_token_file: Option<PathBuf>,

    /// Optional static snapshot JSON file for offline testing or standalone benchmarking.
    #[arg(long)]
    pub static_snapshot_file: Option<PathBuf>,

    /// Interval in milliseconds between control-plane snapshot polls.
    #[arg(long, default_value_t = 1000)]
    pub snapshot_poll_interval_ms: u64,

    /// Interval in seconds between batched activity flushes to the control plane.
    #[arg(long, default_value_t = 15)]
    pub activity_flush_interval_secs: u64,

    /// Interval in milliseconds between scale-from-zero readiness checks while holding a cold request.
    #[arg(long, default_value_t = 200)]
    pub wake_poll_interval_ms: u64,

    /// Allow dialing loopback/dev upstreams (disabled by default for anti-SSRF safety).
    #[arg(long, default_value_t = false)]
    pub allow_loopback_upstreams: bool,

    /// Maximum accepted HTTP request body size in bytes (default: 32 MiB).
    #[arg(long, default_value_t = 33_554_432)]
    pub max_body_bytes: usize,

    /// Logical identifier reported in batched activity payloads to the control plane.
    #[arg(long, default_value = "eyvan-gateway")]
    pub gateway_id: String,

    /// Evaluate router parity commands read as JSON from stdin, write JSON to stdout, and exit.
    #[arg(long, default_value_t = false)]
    pub eval_router_stdin: bool,
}

impl GatewayArgs {
    /// Resolve the shared internal bearer token from `--internal-token` or `--internal-token-file`.
    pub fn resolve_internal_token(&self) -> Result<Option<String>, std::io::Error> {
        if let Some(ref token) = self.internal_token {
            let trimmed = token.trim();
            if !trimmed.is_empty() {
                return Ok(Some(trimmed.to_string()));
            }
        }
        if let Some(ref path) = self.internal_token_file {
            let content = std::fs::read_to_string(path)?;
            let trimmed = content.trim();
            if !trimmed.is_empty() {
                return Ok(Some(trimmed.to_string()));
            }
        }
        Ok(None)
    }
}
