// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Lock-free Prometheus metrics registry and text exposition renderer for `eyvan-gateway`.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

const TTFT_BUCKETS_SECS: &[f64] = &[
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
];
const UPSTREAM_ERR_REASONS: [&str; 6] = [
    "connect",
    "timeout",
    "status_5xx",
    "ssrf_blocked",
    "pre_first_token",
    "other",
];

/// Lock-free Prometheus metrics for the inference data plane.
#[derive(Default)]
pub struct GatewayMetrics {
    active_streams: AtomicI64,
    requests: [AtomicU64; 4], // openai_ok, openai_err, anthropic_ok, anthropic_err
    prefix_lookups_total: AtomicU64,
    prefix_hits_total: AtomicU64,
    prefix_hit_fraction_micros_sum: AtomicU64,
    failovers_total: AtomicU64,
    upstream_errors: [AtomicU64; 6],
    scale_from_zero_wakes_total: AtomicU64,
    snapshot_revision: AtomicU64,
    routable_deployments: AtomicU64,
    prefix_index_entries: AtomicI64,
    ttft_bucket_counts: [AtomicU64; 13],
    ttft_count: AtomicU64,
    ttft_micros_sum: AtomicU64,
}

impl GatewayMetrics {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn inc_active_streams(&self) {
        self.active_streams.fetch_add(1, Ordering::Relaxed);
    }
    pub fn dec_active_streams(&self) {
        self.active_streams.fetch_sub(1, Ordering::Relaxed);
    }
    pub fn active_streams(&self) -> i64 {
        self.active_streams.load(Ordering::Relaxed)
    }
    pub fn inc_failover(&self) {
        self.failovers_total.fetch_add(1, Ordering::Relaxed);
    }
    pub fn inc_scale_from_zero_wake(&self) {
        self.scale_from_zero_wakes_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_request(&self, api_format: &str, ok: bool) {
        let idx = (usize::from(api_format == "anthropic") << 1) | usize::from(!ok);
        self.requests[idx].fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_prefix_lookup(&self, hit_fraction: f64) {
        self.prefix_lookups_total.fetch_add(1, Ordering::Relaxed);
        let c = hit_fraction.clamp(0.0, 1.0);
        if c > 0.0 {
            self.prefix_hits_total.fetch_add(1, Ordering::Relaxed);
            self.prefix_hit_fraction_micros_sum
                .fetch_add((c * 1_000_000.0).round() as u64, Ordering::Relaxed);
        }
    }

    pub fn record_upstream_error(&self, reason: &str) {
        let idx = UPSTREAM_ERR_REASONS
            .iter()
            .position(|&r| r == reason)
            .unwrap_or(5);
        self.upstream_errors[idx].fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_ttft_ms(&self, ttft_ms: f64) {
        if !ttft_ms.is_finite() || ttft_ms < 0.0 {
            return;
        }
        let secs = ttft_ms / 1000.0;
        for (idx, &bound) in TTFT_BUCKETS_SECS.iter().enumerate() {
            if secs <= bound {
                self.ttft_bucket_counts[idx].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.ttft_count.fetch_add(1, Ordering::Relaxed);
        self.ttft_micros_sum
            .fetch_add((ttft_ms * 1000.0).round() as u64, Ordering::Relaxed);
    }

    pub fn set_snapshot_stats(&self, revision: u64, deployments: usize, prefix_entries: usize) {
        self.snapshot_revision.store(revision, Ordering::Relaxed);
        self.routable_deployments
            .store(deployments as u64, Ordering::Relaxed);
        self.prefix_index_entries
            .store(prefix_entries as i64, Ordering::Relaxed);
    }

    pub fn add_prefix_index_entries(&self, delta: isize) {
        if delta != 0 {
            self.prefix_index_entries
                .fetch_add(delta as i64, Ordering::Relaxed);
        }
    }

    /// Render Prometheus text exposition format 0.0.4.
    pub fn render_prometheus(&self) -> String {
        let mut out = String::with_capacity(2048);
        let r = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let ttft_count = r(&self.ttft_count);
        let _ = write!(
            out,
            "# HELP eyvan_gateway_active_streams Currently open proxied inference requests/SSE streams.\n\
             # TYPE eyvan_gateway_active_streams gauge\n\
             eyvan_gateway_active_streams {}\n\
             # HELP eyvan_gateway_requests_total Total inference proxy requests handled by format and outcome.\n\
             # TYPE eyvan_gateway_requests_total counter\n\
             eyvan_gateway_requests_total{{api_format=\"openai\",outcome=\"ok\"}} {}\n\
             eyvan_gateway_requests_total{{api_format=\"openai\",outcome=\"error\"}} {}\n\
             eyvan_gateway_requests_total{{api_format=\"anthropic\",outcome=\"ok\"}} {}\n\
             eyvan_gateway_requests_total{{api_format=\"anthropic\",outcome=\"error\"}} {}\n\
             # HELP eyvan_gateway_prefix_lookups_total Total prefix-locality routing lookups.\n\
             # TYPE eyvan_gateway_prefix_lookups_total counter\n\
             eyvan_gateway_prefix_lookups_total {}\n\
             # HELP eyvan_gateway_prefix_hits_total Requests routed to a replica with positive prefix cache hit.\n\
             # TYPE eyvan_gateway_prefix_hits_total counter\n\
             eyvan_gateway_prefix_hits_total {}\n\
             # HELP eyvan_gateway_prefix_hit_fraction_sum Sum of winning replica prefix hit fractions.\n\
             # TYPE eyvan_gateway_prefix_hit_fraction_sum counter\n\
             eyvan_gateway_prefix_hit_fraction_sum {:.6}\n\
             # HELP eyvan_gateway_failovers_total Pre-first-token automatic failovers across ranked replicas.\n\
             # TYPE eyvan_gateway_failovers_total counter\n\
             eyvan_gateway_failovers_total {}\n\
             # HELP eyvan_gateway_upstream_errors_total Upstream errors by category.\n\
             # TYPE eyvan_gateway_upstream_errors_total counter\n",
            self.active_streams.load(Ordering::Relaxed),
            r(&self.requests[0]),
            r(&self.requests[1]),
            r(&self.requests[2]),
            r(&self.requests[3]),
            r(&self.prefix_lookups_total),
            r(&self.prefix_hits_total),
            (r(&self.prefix_hit_fraction_micros_sum) as f64) / 1_000_000.0,
            r(&self.failovers_total),
        );
        for (reason, c) in UPSTREAM_ERR_REASONS.iter().zip(&self.upstream_errors) {
            let _ = writeln!(
                out,
                "eyvan_gateway_upstream_errors_total{{reason=\"{reason}\"}} {}",
                r(c)
            );
        }
        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_scale_from_zero_wakes_total Control-plane wake RPCs issued for scaled-to-zero deployments.\n\
             # TYPE eyvan_gateway_scale_from_zero_wakes_total counter\n\
             eyvan_gateway_scale_from_zero_wakes_total {}\n\
             # HELP eyvan_gateway_ttft_seconds Time to first token (first response chunk) in seconds.\n\
             # TYPE eyvan_gateway_ttft_seconds histogram",
            r(&self.scale_from_zero_wakes_total),
        );
        for (bound, c) in TTFT_BUCKETS_SECS.iter().zip(&self.ttft_bucket_counts) {
            let _ = writeln!(
                out,
                "eyvan_gateway_ttft_seconds_bucket{{le=\"{bound}\"}} {}",
                r(c)
            );
        }
        let _ = writeln!(
            out,
            "eyvan_gateway_ttft_seconds_bucket{{le=\"+Inf\"}} {ttft_count}\n\
             eyvan_gateway_ttft_seconds_sum {:.6}\n\
             eyvan_gateway_ttft_seconds_count {ttft_count}\n\
             # HELP eyvan_gateway_snapshot_revision Latest applied control-plane routing snapshot revision.\n\
             # TYPE eyvan_gateway_snapshot_revision gauge\n\
             eyvan_gateway_snapshot_revision {}\n\
             # HELP eyvan_gateway_routable_deployments Number of routable deployments loaded in the gateway.\n\
             # TYPE eyvan_gateway_routable_deployments gauge\n\
             eyvan_gateway_routable_deployments {}\n\
             # HELP eyvan_gateway_prefix_index_entries Total bounded prefix chunks currently indexed across all deployments.\n\
             # TYPE eyvan_gateway_prefix_index_entries gauge\n\
             eyvan_gateway_prefix_index_entries {}",
            (r(&self.ttft_micros_sum) as f64) / 1_000_000.0,
            r(&self.snapshot_revision),
            r(&self.routable_deployments),
            self.prefix_index_entries.load(Ordering::Relaxed),
        );
        out
    }
}
