// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared routing snapshot store, pre-baked anti-SSRF endpoints & headers,
//! bounded per-deployment prefix indices, and lock-free atomic runtime state
//! with strict churn cleanup.

use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
pub use eyvan_common::auth::constant_time_eq;
use eyvan_common::auth::{decode_sha256_hex, sha256_bytes};
use http::header::HeaderValue;
use http::Uri;
use http_body_util::Full;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::metrics::GatewayMetrics;
use crate::router::{PrefixLocalityIndex, RouterScoringWeights};
use crate::ssrf::{validate_and_pin_endpoint, PinnedEndpoint, PinnedIpConnector, SsrfError};
use crate::sync::ControlPlaneClient;

pub const UPSTREAM_PATHS: [&str; 5] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/messages/count_tokens",
];

pub fn sha256_hex(secret: &str) -> String {
    eyvan_common::auth::sha256_hex(secret.as_bytes())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatewaySnapshot {
    pub revision: u64,
    #[serde(default)]
    pub unchanged: bool,
    #[serde(default)]
    pub generated_at: Option<String>,
    #[serde(default)]
    pub deployments: Vec<SnapshotDeployment>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct SnapshotDeployment {
    pub id: String,
    pub slug: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub org_id: String,
    #[serde(default)]
    pub project_id: String,
    #[serde(default = "def_active")]
    pub state: String,
    #[serde(default)]
    pub desired_replicas: i64,
    #[serde(default = "def_one")]
    pub revision: u64,
    #[serde(default)]
    pub created_at_epoch: Option<i64>,
    pub api_key_sha256: String,
    pub upstream_api_key: String,
    #[serde(default = "def_engine")]
    pub engine: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub served_model_name: Option<String>,
    #[serde(default)]
    pub effective_served_name: String,
    #[serde(default)]
    pub model_aliases: Vec<String>,
    #[serde(default)]
    pub max_num_seqs: Option<i64>,
    #[serde(default = "def_hold")]
    pub cold_start_hold_timeout_s: u64,
    #[serde(default)]
    pub router_policy: SnapshotRouterPolicy,
    #[serde(default)]
    pub replicas: Vec<SnapshotReplica>,
}

fn def_active() -> String {
    "active".to_string()
}
const fn def_one() -> u64 {
    1
}
fn def_engine() -> String {
    "esurge".to_string()
}
const fn def_hold() -> u64 {
    300
}

impl SnapshotDeployment {
    pub fn effective_model_name(&self) -> &str {
        if !self.effective_served_name.is_empty() {
            &self.effective_served_name
        } else if let Some(s) = self.served_model_name.as_deref().filter(|s| !s.is_empty()) {
            s
        } else {
            &self.model
        }
    }

    pub fn matches_model(&self, requested: &str) -> bool {
        let t = requested.trim();
        t == self.effective_model_name()
            || t == self.model
            || self.model_aliases.iter().any(|a| a == t)
    }

    pub fn has_routable_replica(&self) -> bool {
        self.replicas.iter().any(|r| {
            matches!(r.state.as_str(), "ready" | "preemption_warn")
                && r.endpoint_url
                    .as_deref()
                    .is_some_and(|u| !u.trim().is_empty())
        })
    }

    pub fn is_scaled_to_zero(&self) -> bool {
        self.state == "scaled_to_zero" || self.desired_replicas == 0
    }
}

impl std::fmt::Debug for SnapshotDeployment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SnapshotDeployment")
            .field("id", &self.id)
            .field("slug", &self.slug)
            .field("state", &self.state)
            .field("desired_replicas", &self.desired_replicas)
            .field("revision", &self.revision)
            .field("api_key_sha256", &self.api_key_sha256)
            .field("upstream_api_key", &"<redacted>")
            .field("model", &self.model)
            .field("replicas", &self.replicas.len())
            .finish()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SnapshotRouterPolicy {
    pub prefix_chunk_chars: usize,
    pub prefix_ttl_s: f64,
    pub prefix_max_entries: usize,
    pub weight_prefix_hit: f64,
    pub weight_load: f64,
    pub weight_kv_pressure: f64,
    pub weight_ttft: f64,
    pub kv_soft_limit: f64,
    pub preemption_warn_penalty: f64,
    pub max_connect_retries: usize,
    pub request_timeout_s: f64,
}

impl Default for SnapshotRouterPolicy {
    fn default() -> Self {
        let w = RouterScoringWeights::default();
        Self {
            prefix_chunk_chars: 256,
            prefix_ttl_s: 300.0,
            prefix_max_entries: 50_000,
            weight_prefix_hit: w.weight_prefix_hit,
            weight_load: w.weight_load,
            weight_kv_pressure: w.weight_kv_pressure,
            weight_ttft: w.weight_ttft,
            kv_soft_limit: w.kv_soft_limit,
            preemption_warn_penalty: w.preemption_warn_penalty,
            max_connect_retries: 2,
            request_timeout_s: 600.0,
        }
    }
}

impl SnapshotRouterPolicy {
    pub fn scoring_weights(&self) -> RouterScoringWeights {
        RouterScoringWeights {
            weight_prefix_hit: self.weight_prefix_hit,
            weight_load: self.weight_load,
            weight_kv_pressure: self.weight_kv_pressure,
            weight_ttft: self.weight_ttft,
            kv_soft_limit: self.kv_soft_limit,
            preemption_warn_penalty: self.preemption_warn_penalty,
            idle_bonus: 0.05,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotReplica {
    pub replica_id: String,
    pub state: String,
    #[serde(default)]
    pub endpoint_url: Option<String>,
    #[serde(default)]
    pub cell_id: Option<String>,
    #[serde(default)]
    pub pinned_cell_ip: Option<String>,
    #[serde(default)]
    pub telemetry: SnapshotReplicaTelemetry,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SnapshotReplicaTelemetry {
    pub running_requests: i64,
    pub waiting_requests: i64,
    pub kv_cache_utilization: Option<f64>,
    pub ttft_ms_ewma: Option<f64>,
    pub max_generation_slots: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityBatchPayload {
    pub gateway_id: String,
    pub reported_at_epoch_ms: i64,
    pub deployments: Vec<DeploymentActivityItem>,
    pub replicas: Vec<ReplicaActivityItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeploymentActivityItem {
    pub deployment_id: String,
    pub last_request_epoch_ms: i64,
    pub request_count: u64,
    pub error_count: u64,
    pub prefix_hit_sum: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicaActivityItem {
    pub deployment_id: String,
    pub replica_id: String,
    pub inflight: i64,
    pub ttft_ms_ewma: Option<f64>,
    pub request_count: u64,
    pub error_count: u64,
}

#[inline]
fn atomic_f64_update(slot: &AtomicU64, mut f: impl FnMut(f64) -> f64) {
    let mut cur = slot.load(Ordering::Relaxed);
    while let Err(actual) = slot.compare_exchange_weak(
        cur,
        f(f64::from_bits(cur)).to_bits(),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = actual;
    }
}

pub(crate) struct DeploymentRuntime {
    pub deployment_id: Arc<str>,
    pub is_live: AtomicBool,
    pub dirty: AtomicBool,
    pub last_request_epoch_ms: AtomicI64,
    pub request_count: AtomicU64,
    pub error_count: AtomicU64,
    pub prefix_hit_bits: AtomicU64,
}

impl DeploymentRuntime {
    fn new(id: &str) -> Self {
        Self {
            deployment_id: Arc::from(id),
            is_live: AtomicBool::new(true),
            dirty: AtomicBool::new(false),
            last_request_epoch_ms: AtomicI64::new(0),
            request_count: AtomicU64::new(0),
            error_count: AtomicU64::new(0),
            prefix_hit_bits: AtomicU64::new(0.0_f64.to_bits()),
        }
    }

    #[inline]
    pub fn record(&self, now_ms: i64, prefix_hit: f64, is_error: bool) {
        if !self.is_live.load(Ordering::Acquire) {
            return;
        }
        self.last_request_epoch_ms
            .fetch_max(now_ms, Ordering::Relaxed);
        self.request_count.fetch_add(1, Ordering::Relaxed);
        if is_error {
            self.error_count.fetch_add(1, Ordering::Relaxed);
        } else {
            let d = prefix_hit.clamp(0.0, 1.0);
            if d > 0.0 && d.is_finite() {
                atomic_f64_update(&self.prefix_hit_bits, |cur| cur + d);
            }
        }
        self.dirty.store(true, Ordering::Release);
    }
}

pub(crate) struct ReplicaRuntime {
    pub replica_id: Arc<str>,
    pub deployment_id: RwLock<Arc<str>>,
    pub is_live: AtomicBool,
    pub inflight: AtomicI64,
    pub ttft_bits: AtomicU64,
    pub dirty: AtomicBool,
    pub request_count: AtomicU64,
    pub error_count: AtomicU64,
}

impl ReplicaRuntime {
    fn new(replica_id: &str, deployment_id: Arc<str>) -> Self {
        Self {
            replica_id: Arc::from(replica_id),
            deployment_id: RwLock::new(deployment_id),
            is_live: AtomicBool::new(true),
            inflight: AtomicI64::new(0),
            ttft_bits: AtomicU64::new(f64::NAN.to_bits()),
            dirty: AtomicBool::new(false),
            request_count: AtomicU64::new(0),
            error_count: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn ttft_ms(&self) -> Option<f64> {
        let v = f64::from_bits(self.ttft_bits.load(Ordering::Relaxed));
        (!v.is_nan()).then_some(v)
    }

    #[inline]
    pub fn record_ttft(&self, ttft_ms: f64) {
        if self.is_live.load(Ordering::Acquire) {
            atomic_f64_update(&self.ttft_bits, |p| {
                if p.is_nan() {
                    ttft_ms
                } else {
                    0.3 * ttft_ms + 0.7 * p
                }
            });
        }
    }

    #[inline]
    pub fn record_activity(&self, is_error: bool) {
        if !self.is_live.load(Ordering::Acquire) {
            return;
        }
        self.request_count.fetch_add(1, Ordering::Relaxed);
        if is_error {
            self.error_count.fetch_add(1, Ordering::Relaxed);
        }
        self.dirty.store(true, Ordering::Release);
    }
}

pub(crate) struct BakedEndpoint {
    pub host_header: Option<HeaderValue>,
    pub replica_id_hdr: Option<HeaderValue>,
    pub uris: [Result<Uri, String>; 5],
}

fn bake_endpoint(pinned: &PinnedEndpoint, replica_id: &str) -> BakedEndpoint {
    let authority = match pinned.pinned_ip {
        IpAddr::V4(v4) => format!("{v4}:{}", pinned.port),
        IpAddr::V6(v6) => format!("[{v6}]:{}", pinned.port),
    };
    let base = pinned.base_path.trim_end_matches('/');
    BakedEndpoint {
        host_header: HeaderValue::from_str(&pinned.host_header).ok(),
        replica_id_hdr: HeaderValue::from_str(replica_id).ok(),
        uris: std::array::from_fn(|i| {
            let p = UPSTREAM_PATHS[i];
            format!("{}://{authority}{base}{p}", pinned.scheme)
                .parse::<Uri>()
                .map_err(|e| format!("failed to build upstream URI: {e}"))
        }),
    }
}

pub(crate) struct PreparedReplica {
    pub replica_id: Arc<str>,
    pub endpoint_url: String,
    pub pinned_cell_ip: Option<String>,
    pub is_preemption_warn: bool,
    pub running_requests: i64,
    pub waiting_requests: i64,
    pub capacity_seqs: i64,
    pub kv_cache_utilization: Option<f64>,
    pub telemetry_ttft_ms: Option<f64>,
    pub baked: Result<BakedEndpoint, SsrfError>,
    pub runtime: Arc<ReplicaRuntime>,
}

pub(crate) struct PreparedDeployment {
    pub dep: Arc<SnapshotDeployment>,
    pub api_key_sha256_bytes: Option<[u8; 32]>,
    pub runtime: Arc<DeploymentRuntime>,
    pub prefix_index: Arc<Mutex<PrefixLocalityIndex>>,
    pub prepared_replicas: Vec<PreparedReplica>,
    pub hdr_dep_id: Option<HeaderValue>,
    pub hdr_dep_slug: Option<HeaderValue>,
    pub hdr_upstream_auth: Option<HeaderValue>,
    pub hdr_upstream_x_api_key: Option<HeaderValue>,
}

#[derive(Default)]
struct SnapshotStore {
    deployments_by_id: HashMap<String, Arc<PreparedDeployment>>,
    key_sha_to_dep: HashMap<[u8; 32], Arc<PreparedDeployment>>,
}

#[derive(Debug, Clone)]
pub struct GatewayConfig {
    pub gateway_id: String,
    pub allow_loopback_upstreams: bool,
    pub wake_poll_interval: Duration,
    pub snapshot_poll_interval: Duration,
    pub activity_flush_interval: Duration,
    pub max_body_bytes: usize,
}

/// Central thread-safe gateway state shared across Axum handlers and sync tasks.
pub struct GatewayState {
    pub config: GatewayConfig,
    pub metrics: Arc<GatewayMetrics>,
    pub http_client: Client<PinnedIpConnector, Full<Bytes>>,
    pub control_plane: Option<ControlPlaneClient>,
    snapshot: RwLock<SnapshotStore>,
    replica_runtimes: RwLock<HashMap<Arc<str>, Arc<ReplicaRuntime>>>,
    snapshot_notify: Notify,
    request_seq: AtomicI64,
    applied_revision: AtomicU64,
    start_instant: Instant,
}

impl GatewayState {
    pub fn new(config: GatewayConfig, control_plane: Option<ControlPlaneClient>) -> Self {
        let connector =
            PinnedIpConnector::new(Duration::from_secs(10), config.allow_loopback_upstreams);
        let http_client = Client::builder(TokioExecutor::new())
            .pool_idle_timeout(Duration::from_secs(60))
            .pool_max_idle_per_host(512)
            .http1_read_buf_exact_size(4 * 1024)
            .build(connector);
        Self {
            config,
            metrics: Arc::new(GatewayMetrics::new()),
            http_client,
            control_plane,
            snapshot: RwLock::new(SnapshotStore::default()),
            replica_runtimes: RwLock::new(HashMap::new()),
            snapshot_notify: Notify::new(),
            request_seq: AtomicI64::new(1),
            applied_revision: AtomicU64::new(0),
            start_instant: Instant::now(),
        }
    }

    pub fn now_monotonic_secs(&self) -> f64 {
        self.start_instant.elapsed().as_secs_f64()
    }
    pub fn now_epoch_ms() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64)
    }
    pub fn next_tie_break_seed(&self) -> i64 {
        self.request_seq.fetch_add(1, Ordering::Relaxed)
    }
    pub fn current_revision(&self) -> u64 {
        self.applied_revision.load(Ordering::Acquire)
    }

    pub(crate) fn authenticate_prepared(&self, key: &str) -> Option<Arc<PreparedDeployment>> {
        if key.is_empty() {
            return None;
        }
        let digest = sha256_bytes(key.as_bytes());
        let store = self.snapshot.read().expect("snapshot lock poisoned");
        let prep = store.key_sha_to_dep.get(&digest)?;
        let expected = prep.api_key_sha256_bytes.as_ref()?;
        constant_time_eq(&digest, expected).then(|| Arc::clone(prep))
    }

    pub(crate) fn get_prepared_deployment(&self, id: &str) -> Option<Arc<PreparedDeployment>> {
        self.snapshot
            .read()
            .expect("snapshot lock poisoned")
            .deployments_by_id
            .get(id)
            .map(Arc::clone)
    }

    /// Apply a fresh control-plane snapshot, immediately evicting draining/terminated/removed
    /// replicas and deleted deployments from every in-memory map.
    pub fn apply_snapshot(&self, mut snap: GatewaySnapshot) {
        if snap.unchanged {
            return;
        }

        for dep in &mut snap.deployments {
            dep.api_key_sha256 = dep.api_key_sha256.trim().to_ascii_lowercase();
        }
        let all_live: HashSet<&str> = snap
            .deployments
            .iter()
            .flat_map(|d| &d.replicas)
            .filter(|r| !matches!(r.state.as_str(), "draining" | "replacing" | "terminated"))
            .map(|r| r.replica_id.as_str())
            .collect();

        let mut live_rt: HashMap<String, Arc<ReplicaRuntime>> = HashMap::new();
        {
            let mut runtimes = self
                .replica_runtimes
                .write()
                .expect("runtimes lock poisoned");
            runtimes.retain(|rid, rt| {
                if all_live.contains(rid.as_ref()) {
                    return true;
                }
                rt.is_live.store(false, Ordering::Release);
                rt.ttft_bits.store(f64::NAN.to_bits(), Ordering::Relaxed);
                rt.dirty.store(false, Ordering::Release);
                rt.inflight.load(Ordering::Acquire) > 0
            });
            for dep in &snap.deployments {
                let dep_arc: Arc<str> = Arc::from(dep.id.as_str());
                for rep in dep
                    .replicas
                    .iter()
                    .filter(|r| matches!(r.state.as_str(), "ready" | "preemption_warn"))
                {
                    let rt = match runtimes.get(rep.replica_id.as_str()) {
                        Some(existing) => {
                            existing.is_live.store(true, Ordering::Release);
                            *existing.deployment_id.write().expect("dep id lock") =
                                Arc::clone(&dep_arc);
                            Arc::clone(existing)
                        }
                        None => {
                            let created = Arc::new(ReplicaRuntime::new(
                                &rep.replica_id,
                                Arc::clone(&dep_arc),
                            ));
                            runtimes.insert(Arc::clone(&created.replica_id), Arc::clone(&created));
                            created
                        }
                    };
                    live_rt.insert(rep.replica_id.clone(), rt);
                }
            }
            if runtimes.is_empty() {
                runtimes.shrink_to_fit();
            }
        }
        drop(all_live);

        let (dep_count, total_prefix_entries) = {
            let mut store = self.snapshot.write().expect("snapshot lock poisoned");
            let mut new_deps = HashMap::with_capacity(snap.deployments.len());
            let mut new_keys = HashMap::with_capacity(snap.deployments.len());

            for dep in snap.deployments {
                let dep_id = dep.id.clone();
                let want_ttl = dep.router_policy.prefix_ttl_s.max(1.0);
                let want_max = dep.router_policy.prefix_max_entries.max(64);
                let active_reps: HashSet<&str> = dep
                    .replicas
                    .iter()
                    .filter(|r| {
                        !matches!(r.state.as_str(), "draining" | "replacing" | "terminated")
                    })
                    .map(|r| r.replica_id.as_str())
                    .collect();
                let old_prep = store.deployments_by_id.get(&dep_id);

                let runtime = old_prep.map_or_else(
                    || Arc::new(DeploymentRuntime::new(&dep_id)),
                    |p| {
                        p.runtime.is_live.store(true, Ordering::Release);
                        Arc::clone(&p.runtime)
                    },
                );
                let prefix_index = match old_prep {
                    Some(prev) => {
                        let mut idx = prev.prefix_index.lock().expect("index lock poisoned");
                        if (idx.ttl_s() - want_ttl).abs() > f64::EPSILON
                            || idx.max_entries() != want_max
                        {
                            *idx = PrefixLocalityIndex::new(want_ttl, want_max);
                        } else {
                            for rid in idx.tracked_replicas() {
                                if !active_reps.contains(rid.as_ref()) {
                                    idx.invalidate_replica(&rid);
                                }
                            }
                        }
                        drop(idx);
                        Arc::clone(&prev.prefix_index)
                    }
                    None => Arc::new(Mutex::new(PrefixLocalityIndex::new(want_ttl, want_max))),
                };

                let default_cap = dep.max_num_seqs.unwrap_or(32).max(1);
                let prepared_replicas = dep
                    .replicas
                    .iter()
                    .filter(|r| matches!(r.state.as_str(), "ready" | "preemption_warn"))
                    .filter_map(|rep| {
                        let url = rep
                            .endpoint_url
                            .as_deref()
                            .filter(|u| !u.trim().is_empty())?;
                        let baked = validate_and_pin_endpoint(
                            url,
                            rep.pinned_cell_ip.as_deref(),
                            self.config.allow_loopback_upstreams,
                        )
                        .map(|p| bake_endpoint(&p, &rep.replica_id));
                        let rt = &live_rt[&rep.replica_id];
                        Some(PreparedReplica {
                            replica_id: Arc::clone(&rt.replica_id),
                            endpoint_url: url.to_string(),
                            pinned_cell_ip: rep.pinned_cell_ip.clone(),
                            is_preemption_warn: rep.state == "preemption_warn",
                            running_requests: rep.telemetry.running_requests,
                            waiting_requests: rep.telemetry.waiting_requests,
                            capacity_seqs: rep
                                .telemetry
                                .max_generation_slots
                                .unwrap_or(default_cap)
                                .max(1),
                            kv_cache_utilization: rep.telemetry.kv_cache_utilization,
                            telemetry_ttft_ms: rep.telemetry.ttft_ms_ewma,
                            baked,
                            runtime: Arc::clone(rt),
                        })
                    })
                    .collect();

                let sha = decode_sha256_hex(&dep.api_key_sha256);
                let prep = Arc::new(PreparedDeployment {
                    hdr_dep_id: HeaderValue::from_str(&dep.id).ok(),
                    hdr_dep_slug: HeaderValue::from_str(&dep.slug).ok(),
                    hdr_upstream_auth: HeaderValue::from_str(&format!(
                        "Bearer {}",
                        dep.upstream_api_key
                    ))
                    .ok(),
                    hdr_upstream_x_api_key: HeaderValue::from_str(&dep.upstream_api_key).ok(),
                    dep: Arc::new(dep),
                    api_key_sha256_bytes: sha,
                    runtime,
                    prefix_index,
                    prepared_replicas,
                });
                if let Some(s) = sha {
                    new_keys.insert(s, Arc::clone(&prep));
                }
                new_deps.insert(dep_id, prep);
            }

            for (old_id, old_prep) in &store.deployments_by_id {
                if !new_deps.contains_key(old_id) {
                    old_prep.runtime.is_live.store(false, Ordering::Release);
                    old_prep.runtime.dirty.store(false, Ordering::Release);
                }
            }

            let dep_count = new_deps.len();
            let total = new_deps
                .values()
                .map(|p| p.prefix_index.lock().expect("index lock poisoned").len())
                .sum();
            store.deployments_by_id = new_deps;
            store.key_sha_to_dep = new_keys;
            if dep_count == 0 {
                store.deployments_by_id.shrink_to_fit();
                store.key_sha_to_dep.shrink_to_fit();
            }
            (dep_count, total)
        };

        self.applied_revision
            .store(snap.revision, Ordering::Release);
        self.metrics
            .set_snapshot_stats(snap.revision, dep_count, total_prefix_entries);
        self.snapshot_notify.notify_waiters();
    }

    pub(crate) fn record_prefix_route_prepared(
        &self,
        prep: &PreparedDeployment,
        chunk_hashes: &[[u8; 8]],
        rep_rt: &ReplicaRuntime,
    ) {
        if chunk_hashes.is_empty()
            || !prep.runtime.is_live.load(Ordering::Acquire)
            || !rep_rt.is_live.load(Ordering::Acquire)
        {
            return;
        }
        let mut idx = prep.prefix_index.lock().expect("index lock poisoned");
        let before = idx.len() as isize;
        idx.record_route(chunk_hashes, &rep_rt.replica_id, self.now_monotonic_secs());
        self.metrics
            .add_prefix_index_entries((idx.len() as isize) - before);
    }

    pub fn tracked_inflight_replica_count(&self) -> usize {
        self.replica_runtimes
            .read()
            .expect("runtimes lock")
            .values()
            .filter(|rt| rt.inflight.load(Ordering::Relaxed) > 0)
            .count()
    }

    pub(crate) fn acquire_inflight_runtime(
        self: &Arc<Self>,
        runtime: Arc<ReplicaRuntime>,
    ) -> InflightGuard {
        self.metrics.inc_active_streams();
        runtime.inflight.fetch_add(1, Ordering::AcqRel);
        InflightGuard {
            state: Arc::clone(self),
            runtime,
            released: false,
        }
    }

    fn prune_dead_runtime(&self, replica_id: &str) {
        let mut map = self.replica_runtimes.write().expect("runtimes lock");
        if map.get(replica_id).is_some_and(|rt| {
            !rt.is_live.load(Ordering::Acquire) && rt.inflight.load(Ordering::Acquire) <= 0
        }) {
            map.remove(replica_id);
        }
        if map.is_empty() {
            map.shrink_to_fit();
        }
    }

    pub(crate) fn record_ttft_runtime(&self, runtime: &ReplicaRuntime, ttft_ms: f64) {
        if ttft_ms.is_finite() && ttft_ms >= 0.0 {
            self.metrics.record_ttft_ms(ttft_ms);
            runtime.record_ttft(ttft_ms);
        }
    }

    pub(crate) fn record_activity_runtime(
        &self,
        dep_rt: &DeploymentRuntime,
        rep_rt: Option<&ReplicaRuntime>,
        prefix_hit: f64,
        is_error: bool,
    ) {
        dep_rt.record(Self::now_epoch_ms(), prefix_hit, is_error);
        if let Some(rt) = rep_rt {
            rt.record_activity(is_error);
        }
    }

    pub fn take_activity_batch(&self) -> Option<ActivityBatchPayload> {
        let mut deployments = Vec::new();
        for prep in self
            .snapshot
            .read()
            .expect("snapshot lock")
            .deployments_by_id
            .values()
        {
            let rt = &prep.runtime;
            if rt.is_live.load(Ordering::Acquire) && rt.dirty.swap(false, Ordering::AcqRel) {
                let reqs = rt.request_count.swap(0, Ordering::Relaxed);
                let errs = rt.error_count.swap(0, Ordering::Relaxed);
                let hit_bits = rt
                    .prefix_hit_bits
                    .swap(0.0_f64.to_bits(), Ordering::Relaxed);
                if reqs > 0 || errs > 0 {
                    deployments.push(DeploymentActivityItem {
                        deployment_id: rt.deployment_id.to_string(),
                        last_request_epoch_ms: rt.last_request_epoch_ms.load(Ordering::Relaxed),
                        request_count: reqs,
                        error_count: errs,
                        prefix_hit_sum: f64::from_bits(hit_bits),
                    });
                }
            }
        }

        let mut replicas = Vec::new();
        for rt in self
            .replica_runtimes
            .read()
            .expect("runtimes lock")
            .values()
        {
            if rt.is_live.load(Ordering::Acquire) && rt.dirty.swap(false, Ordering::AcqRel) {
                let reqs = rt.request_count.swap(0, Ordering::Relaxed);
                let errs = rt.error_count.swap(0, Ordering::Relaxed);
                if reqs > 0 || errs > 0 {
                    replicas.push(ReplicaActivityItem {
                        deployment_id: rt.deployment_id.read().expect("dep id lock").to_string(),
                        replica_id: rt.replica_id.to_string(),
                        inflight: rt.inflight.load(Ordering::Relaxed).max(0),
                        ttft_ms_ewma: rt.ttft_ms(),
                        request_count: reqs,
                        error_count: errs,
                    });
                }
            }
        }

        (!deployments.is_empty() || !replicas.is_empty()).then(|| ActivityBatchPayload {
            gateway_id: self.config.gateway_id.clone(),
            reported_at_epoch_ms: Self::now_epoch_ms(),
            deployments,
            replicas,
        })
    }

    pub async fn wait_for_snapshot_change(&self, timeout: Duration) {
        let _ = tokio::time::timeout(timeout, self.snapshot_notify.notified()).await;
    }
}

pub struct InflightGuard {
    state: Arc<GatewayState>,
    runtime: Arc<ReplicaRuntime>,
    released: bool,
}

impl InflightGuard {
    pub fn release_now(&mut self) {
        if !self.released {
            self.released = true;
            let prev = self.runtime.inflight.fetch_sub(1, Ordering::AcqRel);
            self.state.metrics.dec_active_streams();
            if prev <= 1 && !self.runtime.is_live.load(Ordering::Acquire) {
                self.state.prune_dead_runtime(&self.runtime.replica_id);
            }
        }
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.release_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::compute_prefix_chunk_hashes;

    fn sample_deployment(id: &str, key: &str, replica_state: &str) -> SnapshotDeployment {
        SnapshotDeployment {
            id: id.to_string(),
            slug: format!("slug-{id}"),
            name: format!("Dep {id}"),
            org_id: "org-a".to_string(),
            project_id: "proj-a".to_string(),
            state: "active".to_string(),
            desired_replicas: 1,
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
            cold_start_hold_timeout_s: 30,
            router_policy: SnapshotRouterPolicy::default(),
            replicas: vec![SnapshotReplica {
                replica_id: format!("rep-{id}"),
                state: replica_state.to_string(),
                endpoint_url: Some("http://198.51.100.10:8001".to_string()),
                cell_id: Some("cell-1".to_string()),
                pinned_cell_ip: Some("198.51.100.10".to_string()),
                telemetry: SnapshotReplicaTelemetry::default(),
            }],
        }
    }

    fn test_config(gateway_id: &str) -> GatewayConfig {
        GatewayConfig {
            gateway_id: gateway_id.to_string(),
            allow_loopback_upstreams: false,
            wake_poll_interval: Duration::from_millis(20),
            snapshot_poll_interval: Duration::from_millis(100),
            activity_flush_interval: Duration::from_secs(15),
            max_body_bytes: 1024 * 1024,
        }
    }

    fn counts(st: &GatewayState) -> (usize, usize, usize, usize, (usize, usize)) {
        let snap = st.snapshot.read().unwrap();
        let deps = snap.deployments_by_id.len();
        let entries = snap
            .deployments_by_id
            .values()
            .map(|p| p.prefix_index.lock().unwrap().len())
            .sum();
        let dirty_deps = snap
            .deployments_by_id
            .values()
            .filter(|p| {
                p.runtime.is_live.load(Ordering::Acquire) && p.runtime.dirty.load(Ordering::Acquire)
            })
            .count();
        drop(snap);
        let rts = st.replica_runtimes.read().unwrap();
        let ttfts = rts
            .values()
            .filter(|rt| rt.is_live.load(Ordering::Acquire) && rt.ttft_ms().is_some())
            .count();
        let dirty_reps = rts
            .values()
            .filter(|rt| rt.is_live.load(Ordering::Acquire) && rt.dirty.load(Ordering::Acquire))
            .count();
        (deps, entries, ttfts, rts.len(), (dirty_deps, dirty_reps))
    }

    #[test]
    fn snapshot_churn_evicts_draining_replicas_and_deleted_deployments() {
        let state = Arc::new(GatewayState::new(test_config("gw-test"), None));
        let dep1 = sample_deployment("d1", "eyv_inf_secret_key_0001", "ready");
        let dep2 = sample_deployment("d2", "eyv_inf_secret_key_0002", "ready");
        state.apply_snapshot(GatewaySnapshot {
            revision: 1,
            unchanged: false,
            generated_at: None,
            deployments: vec![dep1.clone(), dep2.clone()],
        });

        let hashes = compute_prefix_chunk_hashes("hello world ".repeat(40).as_str(), 32, 64);
        let p1 = state.get_prepared_deployment("d1").unwrap();
        let p2 = state.get_prepared_deployment("d2").unwrap();
        state.record_prefix_route_prepared(&p1, &hashes, &p1.prepared_replicas[0].runtime);
        state.record_prefix_route_prepared(&p2, &hashes, &p2.prepared_replicas[0].runtime);
        state.record_ttft_runtime(&p1.prepared_replicas[0].runtime, 25.0);
        state.record_ttft_runtime(&p2.prepared_replicas[0].runtime, 30.0);
        let (deps, entries, ttfts, _, _) = counts(&state);
        assert_eq!(deps, 2);
        assert!(entries > 0);
        assert_eq!(ttfts, 2);

        state.apply_snapshot(GatewaySnapshot {
            revision: 2,
            unchanged: false,
            generated_at: None,
            deployments: vec![sample_deployment(
                "d1",
                "eyv_inf_secret_key_0001",
                "draining",
            )],
        });
        let (deps, entries, ttfts, _, _) = counts(&state);
        assert_eq!((deps, entries, ttfts), (1, 0, 0));

        state.apply_snapshot(GatewaySnapshot {
            revision: 3,
            unchanged: false,
            generated_at: None,
            deployments: vec![],
        });
        let (deps, entries, ttfts, map_len, _) = counts(&state);
        assert_eq!((deps, entries, ttfts, map_len), (0, 0, 0, 0));
    }

    #[test]
    fn inflight_completion_after_eviction_leaves_zero_leaked_entries() {
        let state = Arc::new(GatewayState::new(test_config("gw-leak-test"), None));
        let dep = sample_deployment("d-inflight", "eyv_inf_secret_key_0009", "ready");
        state.apply_snapshot(GatewaySnapshot {
            revision: 1,
            unchanged: false,
            generated_at: None,
            deployments: vec![dep],
        });

        let prep = state.get_prepared_deployment("d-inflight").unwrap();
        let rep_rt = Arc::clone(&prep.prepared_replicas[0].runtime);
        let mut guard = state.acquire_inflight_runtime(Arc::clone(&rep_rt));
        assert_eq!(counts(&state).3, 1);
        assert_eq!(state.tracked_inflight_replica_count(), 1);

        state.apply_snapshot(GatewaySnapshot {
            revision: 2,
            unchanged: false,
            generated_at: None,
            deployments: vec![],
        });
        assert_eq!(counts(&state).3, 1);

        let hashes = compute_prefix_chunk_hashes("long prompt ".repeat(40).as_str(), 32, 64);
        state.record_ttft_runtime(&rep_rt, 42.0);
        state.record_prefix_route_prepared(&prep, &hashes, &rep_rt);
        state.record_activity_runtime(&prep.runtime, Some(&rep_rt), 0.75, false);
        guard.release_now();

        assert_eq!(state.tracked_inflight_replica_count(), 0);
        assert_eq!(counts(&state), (0, 0, 0, 0, (0, 0)));
    }

    #[test]
    fn uppercase_api_key_sha256_authenticates_and_debug_redacts_secret() {
        let state = Arc::new(GatewayState::new(test_config("gw-auth-test"), None));
        let secret = "eyv_inf_synthetic_secret_redaction_check_001";
        let mut dep = sample_deployment("d-upper", secret, "ready");
        dep.api_key_sha256 = dep.api_key_sha256.to_uppercase();

        let debug_str = format!("{dep:?}");
        assert!(!debug_str.contains(secret));
        assert!(debug_str.contains("<redacted>"));

        state.apply_snapshot(GatewaySnapshot {
            revision: 1,
            unchanged: false,
            generated_at: None,
            deployments: vec![dep],
        });
        assert_eq!(
            state.authenticate_prepared(secret).unwrap().dep.id,
            "d-upper"
        );
    }
}
