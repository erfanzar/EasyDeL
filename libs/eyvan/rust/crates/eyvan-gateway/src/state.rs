// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Shared routing snapshot store, bounded per-deployment prefix indices, and
//! runtime activity/in-flight state with strict churn cleanup.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use http_body_util::Full;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::sync::Notify;

use crate::metrics::GatewayMetrics;
use crate::router::{PrefixLocalityIndex, RouterScoringWeights};
use crate::ssrf::PinnedIpConnector;
use crate::sync::ControlPlaneClient;

/// Snapshot payload returned by `GET /api/v1/internal/gateway/snapshot`.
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

/// One routable managed-inference deployment in a control-plane snapshot.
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
    #[serde(default = "default_active_state")]
    pub state: String,
    #[serde(default)]
    pub desired_replicas: i64,
    #[serde(default = "default_one_u64")]
    pub revision: u64,
    #[serde(default)]
    pub created_at_epoch: Option<i64>,
    pub api_key_sha256: String,
    pub upstream_api_key: String,
    #[serde(default = "default_engine")]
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
    #[serde(default = "default_cold_start_hold_timeout_s")]
    pub cold_start_hold_timeout_s: u64,
    #[serde(default)]
    pub router_policy: SnapshotRouterPolicy,
    #[serde(default)]
    pub replicas: Vec<SnapshotReplica>,
}

impl SnapshotDeployment {
    pub fn effective_model_name(&self) -> &str {
        if !self.effective_served_name.is_empty() {
            &self.effective_served_name
        } else if let Some(ref served) = self.served_model_name {
            if !served.is_empty() {
                return served;
            }
            &self.model
        } else {
            &self.model
        }
    }

    /// Exact parity with `InferenceEngineSpec.matches_model(requested_model)`.
    pub fn matches_model(&self, requested_model: &str) -> bool {
        let target = requested_model.trim();
        target == self.effective_model_name()
            || target == self.model
            || self.model_aliases.iter().any(|alias| alias == target)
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

fn default_active_state() -> String {
    "active".to_string()
}

const fn default_one_u64() -> u64 {
    1
}

fn default_engine() -> String {
    "esurge".to_string()
}

const fn default_cold_start_hold_timeout_s() -> u64 {
    300
}

/// Router policy parameters serialized from `InferenceRouterPolicy`.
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
        Self {
            prefix_chunk_chars: 256,
            prefix_ttl_s: 300.0,
            prefix_max_entries: 50_000,
            weight_prefix_hit: 0.45,
            weight_load: 0.30,
            weight_kv_pressure: 0.20,
            weight_ttft: 0.05,
            kv_soft_limit: 0.85,
            preemption_warn_penalty: 0.35,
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

/// One replica in a control-plane routing snapshot.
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

/// Latest replica telemetry metrics in a control-plane routing snapshot.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SnapshotReplicaTelemetry {
    pub running_requests: i64,
    pub waiting_requests: i64,
    pub kv_cache_utilization: Option<f64>,
    pub ttft_ms_ewma: Option<f64>,
    pub max_generation_slots: Option<i64>,
}

/// Batched activity payload posted to `POST /api/v1/internal/gateway/activity`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityBatchPayload {
    pub gateway_id: String,
    pub reported_at_epoch_ms: i64,
    pub deployments: Vec<DeploymentActivityItem>,
    pub replicas: Vec<ReplicaActivityItem>,
}

/// Per-deployment activity rollup for one flush window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeploymentActivityItem {
    pub deployment_id: String,
    pub last_request_epoch_ms: i64,
    pub request_count: u64,
    pub error_count: u64,
    pub prefix_hit_sum: f64,
}

/// Per-replica activity rollup for one flush window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicaActivityItem {
    pub deployment_id: String,
    pub replica_id: String,
    pub inflight: i64,
    pub ttft_ms_ewma: Option<f64>,
    pub request_count: u64,
    pub error_count: u64,
}

/// Compute lowercase hex SHA-256 of `secret`.
pub fn sha256_hex(secret: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(secret.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Constant-time comparison of two ASCII/UTF-8 byte slices.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    bool::from(a.ct_eq(b))
}

#[derive(Default)]
struct SnapshotStore {
    revision: u64,
    deployments_by_id: HashMap<String, Arc<SnapshotDeployment>>,
    /// Map lowercase SHA-256 hex digest -> deployment ID for O(1) lookup,
    /// followed by constant-time verification against `dep.api_key_sha256`.
    key_sha_to_id: HashMap<String, String>,
    /// Track known replica IDs per deployment so vanished replicas are pruned.
    deployment_replicas: HashMap<String, HashSet<String>>,
    /// Flattened set of all currently live (non-draining/non-terminated) replica IDs.
    live_replicas: HashSet<String>,
}

#[derive(Default)]
struct DeploymentActivityAccum {
    last_request_epoch_ms: i64,
    request_count: u64,
    error_count: u64,
    prefix_hit_sum: f64,
}

#[derive(Default)]
struct ReplicaActivityAccum {
    deployment_id: String,
    request_count: u64,
    error_count: u64,
}

#[derive(Default)]
struct RuntimeStats {
    router_ttft_ms: HashMap<String, f64>,
    pending_deployments: HashMap<String, DeploymentActivityAccum>,
    pending_replicas: HashMap<String, ReplicaActivityAccum>,
}

/// Configuration knobs for [`GatewayState`].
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
    /// Sharded per-deployment prefix locality indices; pruned on deployment removal.
    prefix_indices: RwLock<HashMap<String, Arc<Mutex<PrefixLocalityIndex>>>>,
    /// Per-replica lock-free atomic in-flight counters; pruned on replica removal.
    inflight_counters: RwLock<HashMap<String, Arc<AtomicI64>>>,
    stats: RwLock<RuntimeStats>,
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
            prefix_indices: RwLock::new(HashMap::new()),
            inflight_counters: RwLock::new(HashMap::new()),
            stats: RwLock::new(RuntimeStats::default()),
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

    /// Authenticate a presented deployment API key using SHA-256 lookup + constant-time verification.
    pub fn authenticate_api_key(&self, presented_key: &str) -> Option<Arc<SnapshotDeployment>> {
        if presented_key.is_empty() {
            return None;
        }
        let presented_digest = sha256_hex(presented_key);
        let store = self.snapshot.read().expect("snapshot lock poisoned");
        let dep_id = store.key_sha_to_id.get(&presented_digest)?;
        let dep = store.deployments_by_id.get(dep_id)?;
        if !constant_time_eq(presented_digest.as_bytes(), dep.api_key_sha256.as_bytes()) {
            return None;
        }
        Some(Arc::clone(dep))
    }

    /// Fetch the latest snapshot view of a deployment by ID.
    pub fn get_deployment(&self, deployment_id: &str) -> Option<Arc<SnapshotDeployment>> {
        let store = self.snapshot.read().expect("snapshot lock poisoned");
        store.deployments_by_id.get(deployment_id).map(Arc::clone)
    }

    /// Check whether a deployment is currently routable in the active snapshot.
    pub fn is_deployment_live(&self, deployment_id: &str) -> bool {
        self.snapshot
            .read()
            .expect("snapshot lock poisoned")
            .deployments_by_id
            .contains_key(deployment_id)
    }

    /// Check whether a replica is currently live (not draining/terminated/vanished).
    pub fn is_replica_live(&self, replica_id: &str) -> bool {
        self.snapshot
            .read()
            .expect("snapshot lock poisoned")
            .live_replicas
            .contains(replica_id)
    }

    /// Apply a fresh control-plane snapshot, immediately evicting draining/terminated/removed
    /// replicas and deleted deployments from every in-memory map.
    pub fn apply_snapshot(&self, snap: GatewaySnapshot) {
        if snap.unchanged {
            return;
        }

        let mut new_deployments: HashMap<String, Arc<SnapshotDeployment>> =
            HashMap::with_capacity(snap.deployments.len());
        let mut new_key_map: HashMap<String, String> =
            HashMap::with_capacity(snap.deployments.len());
        let mut new_dep_replicas: HashMap<String, HashSet<String>> =
            HashMap::with_capacity(snap.deployments.len());
        let mut all_live_replicas: HashSet<String> = HashSet::new();

        // Track replicas that transitioned to non-routable draining/terminated states.
        let mut evict_replicas_by_dep: Vec<(String, Vec<String>)> = Vec::new();

        for mut dep in snap.deployments {
            dep.api_key_sha256 = dep.api_key_sha256.trim().to_ascii_lowercase();
            let dep_id = dep.id.clone();
            let mut active_set = HashSet::with_capacity(dep.replicas.len());
            let mut evict_list = Vec::new();
            for rep in &dep.replicas {
                if matches!(rep.state.as_str(), "draining" | "replacing" | "terminated") {
                    evict_list.push(rep.replica_id.clone());
                } else {
                    active_set.insert(rep.replica_id.clone());
                    all_live_replicas.insert(rep.replica_id.clone());
                }
            }
            if !evict_list.is_empty() {
                evict_replicas_by_dep.push((dep_id.clone(), evict_list));
            }
            new_key_map.insert(dep.api_key_sha256.clone(), dep_id.clone());
            new_dep_replicas.insert(dep_id.clone(), active_set);
            new_deployments.insert(dep_id, Arc::new(dep));
        }

        let removed_deployments: Vec<String>;
        let mut vanished_replicas_by_dep: Vec<(String, Vec<String>)> = Vec::new();
        {
            let mut store = self.snapshot.write().expect("snapshot lock poisoned");
            removed_deployments = store
                .deployments_by_id
                .keys()
                .filter(|id| !new_deployments.contains_key(*id))
                .cloned()
                .collect();

            for (dep_id, old_reps) in &store.deployment_replicas {
                if let Some(new_reps) = new_dep_replicas.get(dep_id) {
                    let vanished: Vec<String> = old_reps
                        .iter()
                        .filter(|rid| !new_reps.contains(*rid))
                        .cloned()
                        .collect();
                    if !vanished.is_empty() {
                        vanished_replicas_by_dep.push((dep_id.clone(), vanished));
                    }
                }
            }

            store.revision = snap.revision;
            store.deployments_by_id = new_deployments.clone();
            store.key_sha_to_id = new_key_map;
            store.deployment_replicas = new_dep_replicas;
            store.live_replicas = all_live_replicas.clone();
        }

        // Prune PrefixLocalityIndex entries for deleted deployments and draining/vanished replicas.
        let total_prefix_entries = {
            let mut indices = self
                .prefix_indices
                .write()
                .expect("prefix index lock poisoned");
            for dep_id in &removed_deployments {
                indices.remove(dep_id);
            }
            indices.retain(|dep_id, _| new_deployments.contains_key(dep_id));

            for (dep_id, rids) in evict_replicas_by_dep
                .into_iter()
                .chain(vanished_replicas_by_dep.into_iter())
            {
                if let Some(idx_lock) = indices.get(&dep_id) {
                    let mut idx = idx_lock.lock().expect("per-deployment index lock poisoned");
                    for rid in rids {
                        idx.invalidate_replica(&rid);
                    }
                }
            }

            // Reconcile policy bounds and prune any stale replica IDs that raced with an earlier snapshot.
            for (dep_id, dep) in &new_deployments {
                if let Some(idx_lock) = indices.get(dep_id) {
                    let mut idx = idx_lock.lock().expect("per-deployment index lock poisoned");
                    let want_ttl = dep.router_policy.prefix_ttl_s.max(1.0);
                    let want_max = dep.router_policy.prefix_max_entries.max(64);
                    if (idx.ttl_s() - want_ttl).abs() > f64::EPSILON
                        || idx.max_entries() != want_max
                    {
                        *idx = PrefixLocalityIndex::new(want_ttl, want_max);
                    } else {
                        let stale_rids: Vec<String> = idx
                            .tracked_replicas()
                            .into_iter()
                            .filter(|rid| !all_live_replicas.contains(rid))
                            .collect();
                        for rid in stale_rids {
                            idx.invalidate_replica(&rid);
                        }
                    }
                }
            }

            let mut total = 0usize;
            for idx_lock in indices.values() {
                total += idx_lock
                    .lock()
                    .expect("per-deployment index lock poisoned")
                    .len();
            }
            if indices.is_empty() {
                indices.shrink_to_fit();
            }
            total
        };

        // Pre-populate lock-free inflight counters for active replicas and retain only live or active ones.
        {
            let mut counters = self
                .inflight_counters
                .write()
                .expect("inflight lock poisoned");
            counters
                .retain(|rid, c| all_live_replicas.contains(rid) || c.load(Ordering::Acquire) > 0);
            for dep in new_deployments.values() {
                for rep in &dep.replicas {
                    if matches!(rep.state.as_str(), "ready" | "preemption_warn") {
                        counters
                            .entry(rep.replica_id.clone())
                            .or_insert_with(|| Arc::new(AtomicI64::new(0)));
                    }
                }
            }
            if counters.is_empty() {
                counters.shrink_to_fit();
            }
        }

        // Retain only live deployments and live replicas in TTFT & pending activity maps.
        {
            let mut stats = self.stats.write().expect("stats lock poisoned");
            stats
                .router_ttft_ms
                .retain(|rid, _| all_live_replicas.contains(rid));
            stats
                .pending_deployments
                .retain(|dep_id, _| new_deployments.contains_key(dep_id));
            stats.pending_replicas.retain(|rid, v| {
                all_live_replicas.contains(rid) && new_deployments.contains_key(&v.deployment_id)
            });
            if stats.router_ttft_ms.is_empty() {
                stats.router_ttft_ms.shrink_to_fit();
            }
            if stats.pending_deployments.is_empty() {
                stats.pending_deployments.shrink_to_fit();
            }
            if stats.pending_replicas.is_empty() {
                stats.pending_replicas.shrink_to_fit();
            }
        }

        self.applied_revision
            .store(snap.revision, Ordering::Release);
        self.metrics
            .set_snapshot_stats(snap.revision, new_deployments.len(), total_prefix_entries);
        self.snapshot_notify.notify_waiters();
    }

    /// Obtain (or lazily create) the sharded prefix index for `deployment`.
    pub fn prefix_index_for(
        &self,
        deployment: &SnapshotDeployment,
    ) -> Arc<Mutex<PrefixLocalityIndex>> {
        let want_ttl = deployment.router_policy.prefix_ttl_s.max(1.0);
        let want_max = deployment.router_policy.prefix_max_entries.max(64);
        {
            let indices = self
                .prefix_indices
                .read()
                .expect("prefix index lock poisoned");
            if let Some(existing) = indices.get(&deployment.id) {
                let idx = existing.lock().expect("per-deployment index lock poisoned");
                if (idx.ttl_s() - want_ttl).abs() <= f64::EPSILON && idx.max_entries() == want_max {
                    return Arc::clone(existing);
                }
            }
        }
        let mut indices = self
            .prefix_indices
            .write()
            .expect("prefix index lock poisoned");
        let entry = indices
            .entry(deployment.id.clone())
            .or_insert_with(|| Arc::new(Mutex::new(PrefixLocalityIndex::new(want_ttl, want_max))));
        {
            let mut idx = entry.lock().expect("per-deployment index lock poisoned");
            if (idx.ttl_s() - want_ttl).abs() > f64::EPSILON || idx.max_entries() != want_max {
                *idx = PrefixLocalityIndex::new(want_ttl, want_max);
            }
        }
        Arc::clone(entry)
    }

    /// Record routed prefix chunks and update the Prometheus index-size gauge in O(1).
    /// No-op if the deployment or replica was evicted while the request was in flight.
    pub fn record_prefix_route(
        &self,
        deployment: &SnapshotDeployment,
        chunk_hashes: &[[u8; 8]],
        replica_id: &str,
    ) {
        if chunk_hashes.is_empty() {
            return;
        }
        {
            let store = self.snapshot.read().expect("snapshot lock poisoned");
            let is_live = store
                .deployment_replicas
                .get(&deployment.id)
                .is_some_and(|reps| reps.contains(replica_id));
            if !is_live {
                return;
            }
        }
        let idx_lock = self.prefix_index_for(deployment);
        let delta = {
            let mut idx = idx_lock.lock().expect("per-deployment index lock poisoned");
            let before = idx.len() as isize;
            idx.record_route(chunk_hashes, replica_id, self.now_monotonic_secs());
            (idx.len() as isize) - before
        };
        self.metrics.add_prefix_index_entries(delta);
    }

    /// Return current number of tracked deployment prefix indices (used in leak tests).
    pub fn prefix_index_deployment_count(&self) -> usize {
        self.prefix_indices
            .read()
            .expect("prefix index lock poisoned")
            .len()
    }

    /// Return total indexed prefix chunk entries across all deployments (used in leak tests).
    pub fn total_prefix_index_entries(&self) -> usize {
        let indices = self
            .prefix_indices
            .read()
            .expect("prefix index lock poisoned");
        indices
            .values()
            .map(|l| l.lock().expect("per-deployment index lock poisoned").len())
            .sum()
    }

    /// Return current tracked TTFT replica count (used in leak tests).
    pub fn tracked_ttft_replica_count(&self) -> usize {
        self.stats
            .read()
            .expect("stats lock poisoned")
            .router_ttft_ms
            .len()
    }

    /// Return current number of replicas with non-zero active in-flight requests (used in leak tests).
    pub fn tracked_inflight_replica_count(&self) -> usize {
        self.inflight_counters
            .read()
            .expect("inflight lock poisoned")
            .values()
            .filter(|c| c.load(Ordering::Relaxed) > 0)
            .count()
    }

    /// Return total map size of `inflight_counters` including zero entries (used in leak tests).
    pub fn inflight_map_len(&self) -> usize {
        self.inflight_counters
            .read()
            .expect("inflight lock poisoned")
            .len()
    }

    /// Return `(pending_deployments_len, pending_replicas_len)` (used in leak tests).
    pub fn pending_activity_counts(&self) -> (usize, usize) {
        let stats = self.stats.read().expect("stats lock poisoned");
        (
            stats.pending_deployments.len(),
            stats.pending_replicas.len(),
        )
    }

    pub fn replica_inflight(&self, replica_id: &str) -> i64 {
        self.inflight_counters
            .read()
            .expect("inflight lock poisoned")
            .get(replica_id)
            .map_or(0, |c| c.load(Ordering::Relaxed).max(0))
    }

    pub fn replica_ttft_ms(&self, replica_id: &str) -> Option<f64> {
        self.stats
            .read()
            .expect("stats lock poisoned")
            .router_ttft_ms
            .get(replica_id)
            .copied()
    }

    fn inflight_counter_for(&self, replica_id: &str) -> Arc<AtomicI64> {
        {
            let counters = self
                .inflight_counters
                .read()
                .expect("inflight lock poisoned");
            if let Some(c) = counters.get(replica_id) {
                return Arc::clone(c);
            }
        }
        let mut counters = self
            .inflight_counters
            .write()
            .expect("inflight lock poisoned");
        Arc::clone(
            counters
                .entry(replica_id.to_string())
                .or_insert_with(|| Arc::new(AtomicI64::new(0))),
        )
    }

    /// Increment in-flight counters lock-free and return an RAII guard that always releases on drop.
    pub fn acquire_inflight(self: &Arc<Self>, replica_id: String) -> InflightGuard {
        self.metrics.inc_active_streams();
        let counter = self.inflight_counter_for(&replica_id);
        counter.fetch_add(1, Ordering::AcqRel);
        InflightGuard {
            state: Arc::clone(self),
            replica_id,
            counter,
            released: false,
        }
    }

    fn maybe_prune_dead_inflight_counter(&self, replica_id: &str) {
        if self.is_replica_live(replica_id) {
            return;
        }
        let mut counters = self
            .inflight_counters
            .write()
            .expect("inflight lock poisoned");
        if !self.is_replica_live(replica_id) {
            if let Some(c) = counters.get(replica_id) {
                if c.load(Ordering::Acquire) <= 0 {
                    counters.remove(replica_id);
                }
            }
            if counters.is_empty() {
                counters.shrink_to_fit();
            }
        }
    }

    /// Update per-replica TTFT EWMA (`0.3 * ttft + 0.7 * prev`, matching Python).
    /// Skips map insertion if `replica_id` was evicted while the request was in flight.
    pub fn record_ttft(&self, replica_id: &str, ttft_ms: f64) {
        if !ttft_ms.is_finite() || ttft_ms < 0.0 {
            return;
        }
        self.metrics.record_ttft_ms(ttft_ms);
        if !self.is_replica_live(replica_id) {
            return;
        }
        let mut stats = self.stats.write().expect("stats lock poisoned");
        stats
            .router_ttft_ms
            .entry(replica_id.to_string())
            .and_modify(|prev| *prev = 0.3 * ttft_ms + 0.7 * *prev)
            .or_insert(ttft_ms);
    }

    /// Record batched activity counters for periodic flush to the control plane.
    /// Skips re-inserting entries for evicted deployments or replicas.
    pub fn record_activity(
        &self,
        deployment_id: &str,
        replica_id: Option<&str>,
        prefix_hit: f64,
        is_error: bool,
    ) {
        let (dep_live, rep_live) = {
            let store = self.snapshot.read().expect("snapshot lock poisoned");
            let d = store.deployments_by_id.contains_key(deployment_id);
            let r = replica_id.is_some_and(|rid| store.live_replicas.contains(rid));
            (d, r)
        };
        if !dep_live && !rep_live {
            return;
        }

        let now_ms = Self::now_epoch_ms();
        let mut stats = self.stats.write().expect("stats lock poisoned");
        if dep_live {
            let dep_acc = stats
                .pending_deployments
                .entry(deployment_id.to_string())
                .or_default();
            dep_acc.last_request_epoch_ms = dep_acc.last_request_epoch_ms.max(now_ms);
            dep_acc.request_count += 1;
            if is_error {
                dep_acc.error_count += 1;
            } else {
                dep_acc.prefix_hit_sum += prefix_hit.clamp(0.0, 1.0);
            }
        }

        if rep_live {
            if let Some(rid) = replica_id {
                let rep_acc = stats
                    .pending_replicas
                    .entry(rid.to_string())
                    .or_insert_with(|| ReplicaActivityAccum {
                        deployment_id: deployment_id.to_string(),
                        request_count: 0,
                        error_count: 0,
                    });
                rep_acc.deployment_id = deployment_id.to_string();
                rep_acc.request_count += 1;
                if is_error {
                    rep_acc.error_count += 1;
                }
            }
        }
    }

    /// Drain pending activity into a batch payload for control-plane flushing.
    /// Returns `None` if there is no pending activity to report.
    pub fn take_activity_batch(&self) -> Option<ActivityBatchPayload> {
        let mut stats = self.stats.write().expect("stats lock poisoned");
        if stats.pending_deployments.is_empty() && stats.pending_replicas.is_empty() {
            return None;
        }
        let deployments: Vec<DeploymentActivityItem> = stats
            .pending_deployments
            .drain()
            .map(|(deployment_id, acc)| DeploymentActivityItem {
                deployment_id,
                last_request_epoch_ms: acc.last_request_epoch_ms,
                request_count: acc.request_count,
                error_count: acc.error_count,
                prefix_hit_sum: acc.prefix_hit_sum,
            })
            .collect();

        let inflight_snap: HashMap<String, i64> = self
            .inflight_counters
            .read()
            .expect("inflight lock poisoned")
            .iter()
            .map(|(k, v)| (k.clone(), v.load(Ordering::Relaxed).max(0)))
            .collect();
        let pending_replicas: Vec<(String, ReplicaActivityAccum)> =
            stats.pending_replicas.drain().collect();
        let replicas: Vec<ReplicaActivityItem> = pending_replicas
            .into_iter()
            .map(|(replica_id, acc)| ReplicaActivityItem {
                deployment_id: acc.deployment_id,
                inflight: inflight_snap.get(&replica_id).copied().unwrap_or(0),
                ttft_ms_ewma: stats.router_ttft_ms.get(&replica_id).copied(),
                replica_id,
                request_count: acc.request_count,
                error_count: acc.error_count,
            })
            .collect();

        Some(ActivityBatchPayload {
            gateway_id: self.config.gateway_id.clone(),
            reported_at_epoch_ms: Self::now_epoch_ms(),
            deployments,
            replicas,
        })
    }

    /// Wait until a new snapshot arrives or `timeout` elapses (used by scale-from-zero hold).
    pub async fn wait_for_snapshot_change(&self, timeout: Duration) {
        let notified = self.snapshot_notify.notified();
        let _ = tokio::time::timeout(timeout, notified).await;
    }
}

/// RAII guard guaranteeing `active_streams` and `router_inflight[replica_id]` are always decremented,
/// even if a streaming client disconnects mid-response, and pruning zeroed dead replica entries.
pub struct InflightGuard {
    state: Arc<GatewayState>,
    replica_id: String,
    counter: Arc<AtomicI64>,
    released: bool,
}

impl InflightGuard {
    pub fn release_now(&mut self) {
        if !self.released {
            self.released = true;
            let prev = self.counter.fetch_sub(1, Ordering::AcqRel);
            self.state.metrics.dec_active_streams();
            if prev <= 1 {
                self.state
                    .maybe_prune_dead_inflight_counter(&self.replica_id);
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

    #[test]
    fn snapshot_churn_evicts_draining_replicas_and_deleted_deployments() {
        let state = Arc::new(GatewayState::new(
            GatewayConfig {
                gateway_id: "gw-test".to_string(),
                allow_loopback_upstreams: false,
                wake_poll_interval: Duration::from_millis(20),
                snapshot_poll_interval: Duration::from_millis(100),
                activity_flush_interval: Duration::from_secs(15),
                max_body_bytes: 1024 * 1024,
            },
            None,
        ));

        let dep1 = sample_deployment("d1", "eyv_inf_secret_key_0001", "ready");
        let dep2 = sample_deployment("d2", "eyv_inf_secret_key_0002", "ready");
        state.apply_snapshot(GatewaySnapshot {
            revision: 1,
            unchanged: false,
            generated_at: None,
            deployments: vec![dep1.clone(), dep2.clone()],
        });

        let hashes = compute_prefix_chunk_hashes("hello world ".repeat(40).as_str(), 32, 64);
        {
            let idx1 = state.prefix_index_for(&dep1);
            idx1.lock().unwrap().record_route(&hashes, "rep-d1", 10.0);
            let idx2 = state.prefix_index_for(&dep2);
            idx2.lock().unwrap().record_route(&hashes, "rep-d2", 10.0);
        }
        state.record_ttft("rep-d1", 25.0);
        state.record_ttft("rep-d2", 30.0);
        assert_eq!(state.prefix_index_deployment_count(), 2);
        assert!(state.total_prefix_index_entries() > 0);
        assert_eq!(state.tracked_ttft_replica_count(), 2);

        // Mark rep-d1 draining and delete d2.
        let dep1_draining = sample_deployment("d1", "eyv_inf_secret_key_0001", "draining");
        state.apply_snapshot(GatewaySnapshot {
            revision: 2,
            unchanged: false,
            generated_at: None,
            deployments: vec![dep1_draining],
        });

        assert_eq!(state.prefix_index_deployment_count(), 1);
        assert_eq!(state.total_prefix_index_entries(), 0);
        assert_eq!(state.tracked_ttft_replica_count(), 0);

        // Delete remaining deployment -> zero entries left anywhere.
        state.apply_snapshot(GatewaySnapshot {
            revision: 3,
            unchanged: false,
            generated_at: None,
            deployments: vec![],
        });
        assert_eq!(state.prefix_index_deployment_count(), 0);
        assert_eq!(state.total_prefix_index_entries(), 0);
        assert_eq!(state.tracked_ttft_replica_count(), 0);
        assert_eq!(state.inflight_map_len(), 0);
    }

    #[test]
    fn inflight_completion_after_eviction_leaves_zero_leaked_entries() {
        let state = Arc::new(GatewayState::new(
            GatewayConfig {
                gateway_id: "gw-leak-test".to_string(),
                allow_loopback_upstreams: false,
                wake_poll_interval: Duration::from_millis(20),
                snapshot_poll_interval: Duration::from_millis(100),
                activity_flush_interval: Duration::from_secs(15),
                max_body_bytes: 1024 * 1024,
            },
            None,
        ));

        let dep = sample_deployment("d-inflight", "eyv_inf_secret_key_0009", "ready");
        state.apply_snapshot(GatewaySnapshot {
            revision: 1,
            unchanged: false,
            generated_at: None,
            deployments: vec![dep.clone()],
        });

        // Start an in-flight stream on rep-d-inflight BEFORE the deployment is removed.
        let mut guard = state.acquire_inflight("rep-d-inflight".to_string());
        assert_eq!(state.inflight_map_len(), 1);
        assert_eq!(state.tracked_inflight_replica_count(), 1);

        // Snapshot deletes the deployment while the request is still in flight.
        state.apply_snapshot(GatewaySnapshot {
            revision: 2,
            unchanged: false,
            generated_at: None,
            deployments: vec![],
        });
        assert_eq!(state.inflight_map_len(), 1); // retained only while > 0

        // Now the in-flight request completes and tries to record TTFT, prefix route, activity, and release!
        let hashes = compute_prefix_chunk_hashes("long prompt ".repeat(40).as_str(), 32, 64);
        state.record_ttft("rep-d-inflight", 42.0);
        state.record_prefix_route(&dep, &hashes, "rep-d-inflight");
        state.record_activity(&dep.id, Some("rep-d-inflight"), 0.75, false);
        guard.release_now();

        assert_eq!(state.inflight_map_len(), 0);
        assert_eq!(state.tracked_inflight_replica_count(), 0);
        assert_eq!(state.tracked_ttft_replica_count(), 0);
        assert_eq!(state.prefix_index_deployment_count(), 0);
        assert_eq!(state.total_prefix_index_entries(), 0);
        assert_eq!(state.pending_activity_counts(), (0, 0));
    }

    #[test]
    fn uppercase_api_key_sha256_authenticates_and_debug_redacts_secret() {
        let state = Arc::new(GatewayState::new(
            GatewayConfig {
                gateway_id: "gw-auth-test".to_string(),
                allow_loopback_upstreams: false,
                wake_poll_interval: Duration::from_millis(20),
                snapshot_poll_interval: Duration::from_millis(100),
                activity_flush_interval: Duration::from_secs(15),
                max_body_bytes: 1024 * 1024,
            },
            None,
        ));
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
        let authed = state.authenticate_api_key(secret);
        assert!(authed.is_some());
        assert_eq!(authed.unwrap().id, "d-upper");
    }
}
