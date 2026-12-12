// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Lock-free Prometheus metrics registry and text exposition renderer for `eyvan-gateway`.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

/// Upper bounds (in seconds) for the TTFT Prometheus histogram.
const TTFT_BUCKETS_SECS: &[f64] = &[
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
];

/// Lock-free Prometheus metrics for the inference data plane.
pub struct GatewayMetrics {
    active_streams: AtomicI64,
    requests_openai_ok: AtomicU64,
    requests_openai_err: AtomicU64,
    requests_anthropic_ok: AtomicU64,
    requests_anthropic_err: AtomicU64,
    prefix_lookups_total: AtomicU64,
    prefix_hits_total: AtomicU64,
    prefix_hit_fraction_micros_sum: AtomicU64,
    failovers_total: AtomicU64,
    upstream_errors_connect: AtomicU64,
    upstream_errors_timeout: AtomicU64,
    upstream_errors_status_5xx: AtomicU64,
    upstream_errors_ssrf_blocked: AtomicU64,
    upstream_errors_pre_first_token: AtomicU64,
    upstream_errors_other: AtomicU64,
    scale_from_zero_wakes_total: AtomicU64,
    snapshot_revision: AtomicU64,
    routable_deployments: AtomicU64,
    prefix_index_entries: AtomicI64,
    ttft_bucket_counts: [AtomicU64; 13],
    ttft_count: AtomicU64,
    ttft_micros_sum: AtomicU64,
}

impl Default for GatewayMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl GatewayMetrics {
    pub fn new() -> Self {
        Self {
            active_streams: AtomicI64::new(0),
            requests_openai_ok: AtomicU64::new(0),
            requests_openai_err: AtomicU64::new(0),
            requests_anthropic_ok: AtomicU64::new(0),
            requests_anthropic_err: AtomicU64::new(0),
            prefix_lookups_total: AtomicU64::new(0),
            prefix_hits_total: AtomicU64::new(0),
            prefix_hit_fraction_micros_sum: AtomicU64::new(0),
            failovers_total: AtomicU64::new(0),
            upstream_errors_connect: AtomicU64::new(0),
            upstream_errors_timeout: AtomicU64::new(0),
            upstream_errors_status_5xx: AtomicU64::new(0),
            upstream_errors_ssrf_blocked: AtomicU64::new(0),
            upstream_errors_pre_first_token: AtomicU64::new(0),
            upstream_errors_other: AtomicU64::new(0),
            scale_from_zero_wakes_total: AtomicU64::new(0),
            snapshot_revision: AtomicU64::new(0),
            routable_deployments: AtomicU64::new(0),
            prefix_index_entries: AtomicI64::new(0),
            ttft_bucket_counts: std::array::from_fn(|_| AtomicU64::new(0)),
            ttft_count: AtomicU64::new(0),
            ttft_micros_sum: AtomicU64::new(0),
        }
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

    pub fn record_request(&self, api_format: &str, ok: bool) {
        match (api_format == "anthropic", ok) {
            (false, true) => self.requests_openai_ok.fetch_add(1, Ordering::Relaxed),
            (false, false) => self.requests_openai_err.fetch_add(1, Ordering::Relaxed),
            (true, true) => self.requests_anthropic_ok.fetch_add(1, Ordering::Relaxed),
            (true, false) => self.requests_anthropic_err.fetch_add(1, Ordering::Relaxed),
        };
    }

    pub fn record_prefix_lookup(&self, hit_fraction: f64) {
        self.prefix_lookups_total.fetch_add(1, Ordering::Relaxed);
        let clamped = hit_fraction.clamp(0.0, 1.0);
        if clamped > 0.0 {
            self.prefix_hits_total.fetch_add(1, Ordering::Relaxed);
            let micros = (clamped * 1_000_000.0).round() as u64;
            self.prefix_hit_fraction_micros_sum
                .fetch_add(micros, Ordering::Relaxed);
        }
    }

    pub fn inc_failover(&self) {
        self.failovers_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_upstream_error(&self, reason: &str) {
        match reason {
            "connect" => self.upstream_errors_connect.fetch_add(1, Ordering::Relaxed),
            "timeout" => self.upstream_errors_timeout.fetch_add(1, Ordering::Relaxed),
            "status_5xx" => self
                .upstream_errors_status_5xx
                .fetch_add(1, Ordering::Relaxed),
            "ssrf_blocked" => self
                .upstream_errors_ssrf_blocked
                .fetch_add(1, Ordering::Relaxed),
            "pre_first_token" => self
                .upstream_errors_pre_first_token
                .fetch_add(1, Ordering::Relaxed),
            _ => self.upstream_errors_other.fetch_add(1, Ordering::Relaxed),
        };
    }

    pub fn inc_scale_from_zero_wake(&self) {
        self.scale_from_zero_wakes_total
            .fetch_add(1, Ordering::Relaxed);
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
        let micros = (ttft_ms * 1000.0).round() as u64;
        self.ttft_micros_sum.fetch_add(micros, Ordering::Relaxed);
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

        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_active_streams Currently open proxied inference requests/SSE streams."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_active_streams gauge");
        let _ = writeln!(
            out,
            "eyvan_gateway_active_streams {}",
            self.active_streams.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_requests_total Total inference proxy requests handled by format and outcome."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_requests_total counter");
        let _ = writeln!(
            out,
            "eyvan_gateway_requests_total{{api_format=\"openai\",outcome=\"ok\"}} {}",
            self.requests_openai_ok.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "eyvan_gateway_requests_total{{api_format=\"openai\",outcome=\"error\"}} {}",
            self.requests_openai_err.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "eyvan_gateway_requests_total{{api_format=\"anthropic\",outcome=\"ok\"}} {}",
            self.requests_anthropic_ok.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "eyvan_gateway_requests_total{{api_format=\"anthropic\",outcome=\"error\"}} {}",
            self.requests_anthropic_err.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_prefix_lookups_total Total prefix-locality routing lookups."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_prefix_lookups_total counter");
        let _ = writeln!(
            out,
            "eyvan_gateway_prefix_lookups_total {}",
            self.prefix_lookups_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_prefix_hits_total Requests routed to a replica with positive prefix cache hit."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_prefix_hits_total counter");
        let _ = writeln!(
            out,
            "eyvan_gateway_prefix_hits_total {}",
            self.prefix_hits_total.load(Ordering::Relaxed)
        );

        let hit_sum =
            (self.prefix_hit_fraction_micros_sum.load(Ordering::Relaxed) as f64) / 1_000_000.0;
        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_prefix_hit_fraction_sum Sum of winning replica prefix hit fractions."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_prefix_hit_fraction_sum counter");
        let _ = writeln!(out, "eyvan_gateway_prefix_hit_fraction_sum {hit_sum:.6}");

        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_failovers_total Pre-first-token automatic failovers across ranked replicas."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_failovers_total counter");
        let _ = writeln!(
            out,
            "eyvan_gateway_failovers_total {}",
            self.failovers_total.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_upstream_errors_total Upstream errors by category."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_upstream_errors_total counter");
        let _ = writeln!(
            out,
            "eyvan_gateway_upstream_errors_total{{reason=\"connect\"}} {}",
            self.upstream_errors_connect.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "eyvan_gateway_upstream_errors_total{{reason=\"timeout\"}} {}",
            self.upstream_errors_timeout.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "eyvan_gateway_upstream_errors_total{{reason=\"status_5xx\"}} {}",
            self.upstream_errors_status_5xx.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "eyvan_gateway_upstream_errors_total{{reason=\"ssrf_blocked\"}} {}",
            self.upstream_errors_ssrf_blocked.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "eyvan_gateway_upstream_errors_total{{reason=\"pre_first_token\"}} {}",
            self.upstream_errors_pre_first_token.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "eyvan_gateway_upstream_errors_total{{reason=\"other\"}} {}",
            self.upstream_errors_other.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_scale_from_zero_wakes_total Control-plane wake RPCs issued for scaled-to-zero deployments."
        );
        let _ = writeln!(
            out,
            "# TYPE eyvan_gateway_scale_from_zero_wakes_total counter"
        );
        let _ = writeln!(
            out,
            "eyvan_gateway_scale_from_zero_wakes_total {}",
            self.scale_from_zero_wakes_total.load(Ordering::Relaxed)
        );

        let ttft_count = self.ttft_count.load(Ordering::Relaxed);
        let ttft_sum_secs = (self.ttft_micros_sum.load(Ordering::Relaxed) as f64) / 1_000_000.0;
        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_ttft_seconds Time to first token (first response chunk) in seconds."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_ttft_seconds histogram");
        for (idx, &bound) in TTFT_BUCKETS_SECS.iter().enumerate() {
            let count = self.ttft_bucket_counts[idx].load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "eyvan_gateway_ttft_seconds_bucket{{le=\"{bound}\"}} {count}"
            );
        }
        let _ = writeln!(
            out,
            "eyvan_gateway_ttft_seconds_bucket{{le=\"+Inf\"}} {ttft_count}"
        );
        let _ = writeln!(out, "eyvan_gateway_ttft_seconds_sum {ttft_sum_secs:.6}");
        let _ = writeln!(out, "eyvan_gateway_ttft_seconds_count {ttft_count}");

        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_snapshot_revision Latest applied control-plane routing snapshot revision."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_snapshot_revision gauge");
        let _ = writeln!(
            out,
            "eyvan_gateway_snapshot_revision {}",
            self.snapshot_revision.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_routable_deployments Number of routable deployments loaded in the gateway."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_routable_deployments gauge");
        let _ = writeln!(
            out,
            "eyvan_gateway_routable_deployments {}",
            self.routable_deployments.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP eyvan_gateway_prefix_index_entries Total bounded prefix chunks currently indexed across all deployments."
        );
        let _ = writeln!(out, "# TYPE eyvan_gateway_prefix_index_entries gauge");
        let _ = writeln!(
            out,
            "eyvan_gateway_prefix_index_entries {}",
            self.prefix_index_entries.load(Ordering::Relaxed)
        );

        out
    }
}
