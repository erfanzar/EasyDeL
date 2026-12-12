// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Deterministic, side-effect-free Eyvan scheduling policy core.
//!
//! Mirrors `eyvan.domain.scheduler` with exact IBM General Decimal arithmetic,
//! hierarchical weighted DRF queuing, elastic subset packing, atomic pod groups,
//! TPU chip-sharing allocation, and atomic multi-cell gang preemption.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::decimal::Dec;
use crate::models::{
    py_str_repr, Budget, CapacityCell, CapacityLease, CellInfeasibility, FastVec, IdentityScope,
    Infeasibility, InfeasibilityCode, PlacementDecision, PlacementMode, PlacementScore,
    PreemptionActionKind, PreemptionPlan, PreemptionVictim, PriorityBand, Quota, ResourceInterner,
    SchedulingResult, WorkerResourceScope, WorkloadSpec,
};
use crate::sha256::make_lease_id;
use crate::tpu_chips::pick_chips;

struct FastCell {
    cell: CapacityCell,
    capacity: FastVec,
    unit_prices: FastVec,
    max_replica_resources: Option<FastVec>,
    declares_prices: bool,
    alive: bool,
}

impl FastCell {
    fn label(&self, key: &str) -> Option<&str> {
        // Labels are canonically sorted by key.
        if self.cell.labels.len() <= 8 {
            for (k, v) in &self.cell.labels {
                if k == key {
                    return Some(v.as_str());
                }
            }
            None
        } else {
            self.cell
                .labels
                .binary_search_by(|(k, _)| k.as_str().cmp(key))
                .ok()
                .map(|idx| self.cell.labels[idx].1.as_str())
        }
    }

    fn topology_val(&self, key: &str) -> Option<&str> {
        if self.cell.topology.len() <= 8 {
            for (k, v) in &self.cell.topology {
                if k == key {
                    return Some(v.as_str());
                }
            }
            None
        } else {
            self.cell
                .topology
                .binary_search_by(|(k, _)| k.as_str().cmp(key))
                .ok()
                .map(|idx| self.cell.topology[idx].1.as_str())
        }
    }
}

struct FastGang {
    gang_id: String,
    replicas: i64,
    resources_per_replica: FastVec,
    required_topology: Vec<(String, String)>,
}

struct FastWorkload {
    spec: WorkloadSpec,
    gangs: Vec<FastGang>,
    total_resources: FastVec,
    allocation_resources: FastVec,
    scopes: [IdentityScope; 3],
}

struct FastLease {
    lease: CapacityLease,
    cell_idx: usize,
    resources: FastVec,
    resource_hours_reserved: FastVec,
    scopes: [IdentityScope; 3],
}

struct FastQuota {
    limit: FastVec,
    weight: Dec,
}

struct FastBudget {
    limit: Dec,
    spent: Dec,
    accelerator_hour_limits: FastVec,
    accelerator_hours_spent: FastVec,
    hard_limit: bool,
}

/// Incremental lease indexes matching Python `_LeaseAccounting`.
/// Preserves exact insertion order for `leases_by_cell` and `leases_by_workload`.
struct LeaseAccounting {
    leases: Vec<FastLease>,
    leases_by_cell: Vec<Vec<usize>>,
    leases_by_workload: FxHashMap<String, Vec<usize>>,
    usage_by_cell: Vec<FastVec>,
    usage_by_scope: FxHashMap<IdentityScope, FastVec>,
    reserved_cost_by_scope: FxHashMap<IdentityScope, Dec>,
    resource_hours_by_scope: FxHashMap<IdentityScope, FastVec>,
    track_budgets: bool,
    prec: usize,
}

impl LeaseAccounting {
    fn new(cell_count: usize, track_budgets: bool, prec: usize) -> Self {
        Self {
            leases: Vec::new(),
            leases_by_cell: vec![Vec::new(); cell_count],
            leases_by_workload: FxHashMap::default(),
            usage_by_cell: vec![FastVec::empty(); cell_count],
            usage_by_scope: FxHashMap::default(),
            reserved_cost_by_scope: FxHashMap::default(),
            resource_hours_by_scope: FxHashMap::default(),
            track_budgets,
            prec,
        }
    }

    fn add(&mut self, lease: FastLease) {
        let idx = self.leases.len();
        let cell_idx = lease.cell_idx;
        self.leases_by_cell[cell_idx].push(idx);
        self.leases_by_workload
            .entry(lease.lease.workload_id.clone())
            .or_default()
            .push(idx);
        self.usage_by_cell[cell_idx].add_assign(&lease.resources, self.prec);
        for scope in &lease.scopes {
            self.usage_by_scope
                .entry(scope.clone())
                .or_default()
                .add_assign(&lease.resources, self.prec);
            if self.track_budgets {
                let entry = self
                    .reserved_cost_by_scope
                    .entry(scope.clone())
                    .or_insert(Dec::ZERO);
                *entry = entry.add(&lease.lease.reserved_cost, self.prec);
                self.resource_hours_by_scope
                    .entry(scope.clone())
                    .or_default()
                    .add_assign(&lease.resource_hours_reserved, self.prec);
            }
        }
        self.leases.push(lease);
    }

    fn usage(&self, scope: &IdentityScope) -> Option<&FastVec> {
        self.usage_by_scope.get(scope)
    }

    fn reserved_cost(&self, scope: &IdentityScope) -> &Dec {
        self.reserved_cost_by_scope.get(scope).unwrap_or(&Dec::ZERO)
    }

    fn resource_hours(&self, scope: &IdentityScope) -> Option<&FastVec> {
        self.resource_hours_by_scope.get(scope)
    }

    fn remaining(&self, cell_idx: usize, capacity: &FastVec) -> FastVec {
        let used = &self.usage_by_cell[cell_idx];
        capacity.sub_clamped(used, self.prec)
    }

    #[inline]
    fn cell_has_leases(&self, cell_idx: usize) -> bool {
        !self.leases_by_cell[cell_idx].is_empty()
    }

    #[inline]
    fn leases_for_cell(&self, cell_idx: usize) -> &[usize] {
        &self.leases_by_cell[cell_idx]
    }

    #[inline]
    fn leases_for_workload(&self, workload_id: &str) -> &[usize] {
        self.leases_by_workload
            .get(workload_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

#[derive(Clone, Eq, PartialEq)]
struct ScopeHeapEntry {
    share: Dec,
    tenant_id: String,
    project_id: String,
    principal_id: String,
    version: u64,
    scope: IdentityScope,
}

impl Ord for ScopeHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.share
            .cmp(&other.share)
            .then_with(|| self.tenant_id.cmp(&other.tenant_id))
            .then_with(|| self.project_id.cmp(&other.project_id))
            .then_with(|| self.principal_id.cmp(&other.principal_id))
            .then_with(|| self.version.cmp(&other.version))
    }
}

impl PartialOrd for ScopeHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Eq, PartialEq)]
struct WorkloadHeapEntry {
    queue_position: i64,
    workload_id: String,
    attempt: i64,
    workload_idx: usize,
}

impl Ord for WorkloadHeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.queue_position
            .cmp(&other.queue_position)
            .then_with(|| self.workload_id.cmp(&other.workload_id))
            .then_with(|| self.attempt.cmp(&other.attempt))
    }
}

impl PartialOrd for WorkloadHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Incremental tenant/project/principal DRF queue with lazy heap updates.
struct HierarchicalDrfQueue {
    workloads: FxHashMap<IdentityScope, BinaryHeap<Reverse<WorkloadHeapEntry>>>,
    parent: FxHashMap<IdentityScope, Option<IdentityScope>>,
    active_children: FxHashMap<Option<IdentityScope>, FxHashSet<IdentityScope>>,
    heaps: FxHashMap<Option<IdentityScope>, BinaryHeap<Reverse<ScopeHeapEntry>>>,
    versions: FxHashMap<IdentityScope, u64>,
    next_version: u64,
}

impl HierarchicalDrfQueue {
    fn new<F>(workload_indices: &[usize], all_workloads: &[FastWorkload], share: &F) -> Self
    where
        F: Fn(&IdentityScope) -> Dec,
    {
        let mut queue = Self {
            workloads: FxHashMap::default(),
            parent: FxHashMap::default(),
            active_children: FxHashMap::default(),
            heaps: FxHashMap::default(),
            versions: FxHashMap::default(),
            next_version: 0,
        };

        for &w_idx in workload_indices {
            let w = &all_workloads[w_idx];
            let [tenant, project, principal] = &w.scopes;
            queue.parent.insert(tenant.clone(), None);
            queue.parent.insert(project.clone(), Some(tenant.clone()));
            queue
                .parent
                .insert(principal.clone(), Some(project.clone()));
            queue
                .active_children
                .entry(None)
                .or_default()
                .insert(tenant.clone());
            queue
                .active_children
                .entry(Some(tenant.clone()))
                .or_default()
                .insert(project.clone());
            queue
                .active_children
                .entry(Some(project.clone()))
                .or_default()
                .insert(principal.clone());
            queue
                .workloads
                .entry(principal.clone())
                .or_default()
                .push(Reverse(WorkloadHeapEntry {
                    queue_position: w.spec.queue_position,
                    workload_id: w.spec.workload_id.clone(),
                    attempt: w.spec.attempt,
                    workload_idx: w_idx,
                }));
        }

        let scopes: Vec<IdentityScope> = queue.parent.keys().cloned().collect();
        for scope in scopes {
            queue.push_scope(&scope, share);
        }
        queue
    }

    fn is_empty(&self) -> bool {
        self.active_children
            .get(&None)
            .is_none_or(FxHashSet::is_empty)
    }

    fn pop(&mut self) -> usize {
        let tenant = self.peek_child(None);
        let project = self.peek_child(Some(&tenant));
        let principal = self.peek_child(Some(&project));
        let entry = self
            .workloads
            .get_mut(&principal)
            .expect("active principal")
            .pop()
            .expect("non-empty workload heap")
            .0;
        if self
            .workloads
            .get(&principal)
            .is_none_or(BinaryHeap::is_empty)
        {
            self.deactivate(&principal);
        }
        entry.workload_idx
    }

    fn refresh_scopes<F>(&mut self, scopes: &[IdentityScope; 3], share: &F)
    where
        F: Fn(&IdentityScope) -> Dec,
    {
        for scope in scopes {
            if self.versions.contains_key(scope) {
                self.push_scope(scope, share);
            }
        }
    }

    fn push_scope<F>(&mut self, scope: &IdentityScope, share: &F)
    where
        F: Fn(&IdentityScope) -> Dec,
    {
        self.next_version += 1;
        let version = self.next_version;
        self.versions.insert(scope.clone(), version);
        let parent = self.parent.get(scope).cloned().unwrap_or(None);
        self.heaps
            .entry(parent)
            .or_default()
            .push(Reverse(ScopeHeapEntry {
                share: share(scope),
                tenant_id: scope.tenant_id.clone(),
                project_id: scope.project_id.clone().unwrap_or_default(),
                principal_id: scope.principal_id.clone().unwrap_or_default(),
                version,
                scope: scope.clone(),
            }));
    }

    fn peek_child(&mut self, parent: Option<&IdentityScope>) -> IdentityScope {
        let key = parent.cloned();
        let heap = self.heaps.get_mut(&key).expect("parent heap exists");
        loop {
            let top = &heap.peek().expect("non-empty child heap").0;
            if self.versions.get(&top.scope) == Some(&top.version) {
                return top.scope.clone();
            }
            heap.pop();
        }
    }

    fn deactivate(&mut self, scope: &IdentityScope) {
        self.versions.remove(scope);
        let parent = self.parent.get(scope).cloned().unwrap_or(None);
        if let Some(siblings) = self.active_children.get_mut(&parent) {
            siblings.remove(scope);
            if siblings.is_empty() {
                if let Some(parent_scope) = parent {
                    self.deactivate(&parent_scope);
                }
            }
        }
    }
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct PreemptionSortKey {
    preferred_cell_rank: usize,
    preferred_label_misses: usize,
    route_priority: i64,
    capacity_class_rank: usize,
    startup_latency_seconds: i64,
    cost_unknown: bool,
    estimated_cost: Dec,
    victim_priority_sum: i64,
    victim_count: usize,
    fractional_waste: Dec,
    victim_lease_ids: Vec<String>,
    cell_id: String,
}

struct PreemptionCandidate {
    plan: PreemptionPlan,
    replacement_cell_idx: usize,
    replacement_resources: FastVec,
    replacement_resource_hours: FastVec,
    sort_key: PreemptionSortKey,
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct VictimSortKey {
    priority: i32,
    action_rank: u8,
    neg_coverage: Dec,
    grace_period_seconds: i64,
    reserved_cost: Dec,
    lease_id: String,
}

enum OneDecision {
    Placed {
        decision: Box<PlacementDecision>,
        leases: Vec<FastLease>,
    },
    Preempted {
        plan: Box<PreemptionPlan>,
        replacement: Box<FastLease>,
        cell_idx: usize,
    },
    Infeasible(Infeasibility),
}

type AffordableSnapshot = Vec<((usize, usize), (Dec, Vec<usize>))>;

struct CandidatePack {
    cell_idx: usize,
    hourly_cost: Dec,
    reserved_cost: Dec,
    resource_hours: FastVec,
    score: PlacementScore,
}

/// Pure Rust scheduler matching `eyvan.domain.scheduler.Scheduler`.
pub struct Scheduler {
    currency: String,
    prec: usize,
}

impl Scheduler {
    pub fn new(currency: &str, prec: usize) -> Result<Self, String> {
        if currency.is_empty() || currency != currency.trim() {
            return Err("currency must be a non-empty, trimmed string".to_string());
        }
        if prec == 0 {
            return Err("decimal precision must be positive".to_string());
        }
        Ok(Self {
            currency: currency.to_uppercase(),
            prec,
        })
    }

    pub fn currency(&self) -> &str {
        &self.currency
    }

    pub fn schedule(
        &self,
        workloads: Vec<WorkloadSpec>,
        cells: Vec<CapacityCell>,
        leases: Vec<CapacityLease>,
        quotas: Vec<Quota>,
        budgets: Vec<Budget>,
    ) -> Result<SchedulingResult, String> {
        // 1. Validate uniqueness in exact Python order.
        let mut seen_cells: FxHashSet<&str> =
            FxHashSet::with_capacity_and_hasher(cells.len(), Default::default());
        for cell in &cells {
            if !seen_cells.insert(cell.cell_id.as_str()) {
                return Err(format!("duplicate cell_id {}", py_str_repr(&cell.cell_id)));
            }
        }
        let mut seen_quota_scopes: FxHashSet<&IdentityScope> =
            FxHashSet::with_capacity_and_hasher(quotas.len(), Default::default());
        for quota in &quotas {
            if !seen_quota_scopes.insert(&quota.scope) {
                return Err(format!(
                    "duplicate quota scope {}",
                    quota.scope.tuple_repr()
                ));
            }
        }
        let mut seen_budget_scopes: FxHashSet<&IdentityScope> =
            FxHashSet::with_capacity_and_hasher(budgets.len(), Default::default());
        for budget in &budgets {
            if !seen_budget_scopes.insert(&budget.scope) {
                return Err(format!(
                    "duplicate budget scope {}",
                    budget.scope.tuple_repr()
                ));
            }
        }
        let mut seen_workloads: FxHashSet<&str> =
            FxHashSet::with_capacity_and_hasher(workloads.len(), Default::default());
        for w in &workloads {
            if !seen_workloads.insert(w.workload_id.as_str()) {
                return Err(format!(
                    "duplicate workload_id {}",
                    py_str_repr(&w.workload_id)
                ));
            }
        }
        let mut seen_leases: FxHashSet<&str> =
            FxHashSet::with_capacity_and_hasher(leases.len(), Default::default());
        for l in &leases {
            if !seen_leases.insert(l.lease_id.as_str()) {
                return Err(format!("duplicate lease_id {}", py_str_repr(&l.lease_id)));
            }
        }

        // Duplicate (workload_id, attempt) between pending workloads and active leases.
        if !workloads.is_empty() && !leases.is_empty() {
            let active_attempts: FxHashSet<(&str, i64)> = leases
                .iter()
                .map(|l| (l.workload_id.as_str(), l.attempt))
                .collect();
            let mut dup_attempts: Vec<(&str, i64)> = workloads
                .iter()
                .filter_map(|w| {
                    let key = (w.workload_id.as_str(), w.attempt);
                    active_attempts.contains(&key).then_some(key)
                })
                .collect();
            if !dup_attempts.is_empty() {
                dup_attempts.sort_unstable();
                let (wid, attempt) = dup_attempts[0];
                return Err(format!(
                    "pending workload already has an active lease: ({}, {attempt})",
                    py_str_repr(wid)
                ));
            }
        }

        // Unknown cells referenced by active leases.
        let mut unknown_cells: Vec<&str> = leases
            .iter()
            .filter_map(|l| {
                (!seen_cells.contains(l.cell_id.as_str())).then_some(l.cell_id.as_str())
            })
            .collect();
        if !unknown_cells.is_empty() {
            unknown_cells.sort_unstable();
            return Err(format!(
                "lease references unknown cell {}",
                py_str_repr(unknown_cells[0])
            ));
        }

        // Build resource interner from all resource names in the snapshot.
        let mut all_names: Vec<String> = Vec::with_capacity(16);
        for w in &workloads {
            for g in &w.gangs {
                for (name, _) in &g.resources_per_replica.items {
                    all_names.push(name.clone());
                }
            }
        }
        for c in &cells {
            for (name, _) in &c.capacity.items {
                all_names.push(name.clone());
            }
            for (name, _) in &c.unit_prices.items {
                all_names.push(name.clone());
            }
            if let Some(ref max_r) = c.max_replica_resources {
                for (name, _) in &max_r.items {
                    all_names.push(name.clone());
                }
            }
        }
        for l in &leases {
            for (name, _) in &l.resources.items {
                all_names.push(name.clone());
            }
            for (name, _) in &l.resource_hours_reserved.items {
                all_names.push(name.clone());
            }
        }
        for q in &quotas {
            for (name, _) in &q.limit.items {
                all_names.push(name.clone());
            }
        }
        for b in &budgets {
            for (name, _) in &b.accelerator_hour_limits.items {
                all_names.push(name.clone());
            }
            for (name, _) in &b.accelerator_hours_spent.items {
                all_names.push(name.clone());
            }
        }
        let interner = ResourceInterner::from_names(all_names);

        // Sort cells once by cell_id so every scheduling pass scans in deterministic order.
        let mut sorted_cells = cells;
        sorted_cells.sort_by(|a, b| a.cell_id.cmp(&b.cell_id));
        let mut cell_id_to_idx: FxHashMap<String, usize> =
            FxHashMap::with_capacity_and_hasher(sorted_cells.len(), Default::default());
        let mut fast_cells: Vec<FastCell> = Vec::with_capacity(sorted_cells.len());
        let mut aggregate_capacity = FastVec::empty();
        for (idx, cell) in sorted_cells.into_iter().enumerate() {
            cell_id_to_idx.insert(cell.cell_id.clone(), idx);
            let capacity = interner.intern_vec(&cell.capacity);
            let unit_prices = interner.intern_vec(&cell.unit_prices);
            let max_replica_resources = cell
                .max_replica_resources
                .as_ref()
                .map(|v| interner.intern_vec(v));
            let declares_prices = !unit_prices.is_empty();
            if cell.enabled {
                aggregate_capacity.add_assign(&capacity, self.prec);
            }
            fast_cells.push(FastCell {
                cell,
                capacity,
                unit_prices,
                max_replica_resources,
                declares_prices,
                alive: true,
            });
        }
        let mut alive_cells = fast_cells.len();

        // Check active lease overcommit per cell (before currency check, matching Python order).
        let mut fast_leases: Vec<FastLease> = Vec::with_capacity(leases.len());
        let mut check_usage_by_cell: FxHashMap<usize, FastVec> = FxHashMap::default();
        for lease in leases {
            let cell_idx = cell_id_to_idx[&lease.cell_id];
            let resources = interner.intern_vec(&lease.resources);
            let resource_hours_reserved = interner.intern_vec(&lease.resource_hours_reserved);
            check_usage_by_cell
                .entry(cell_idx)
                .or_default()
                .add_assign(&resources, self.prec);
            let scopes = lease.identity.scopes();
            fast_leases.push(FastLease {
                lease,
                cell_idx,
                resources,
                resource_hours_reserved,
                scopes,
            });
        }
        let mut overcommitted: Vec<&str> = check_usage_by_cell
            .iter()
            .filter_map(|(&cell_idx, used)| {
                (!used.fits_within(&fast_cells[cell_idx].capacity))
                    .then_some(fast_cells[cell_idx].cell.cell_id.as_str())
            })
            .collect();
        if !overcommitted.is_empty() {
            overcommitted.sort_unstable();
            return Err(format!(
                "active leases overcommit cell {}",
                py_str_repr(overcommitted[0])
            ));
        }

        // Check budget currency.
        let mut wrong_currencies: Vec<&str> = budgets
            .iter()
            .filter_map(|b| (b.currency != self.currency).then_some(b.currency.as_str()))
            .collect();
        if !wrong_currencies.is_empty() {
            wrong_currencies.sort_unstable();
            return Err(format!(
                "budget currency {} does not match scheduler currency {}",
                py_str_repr(wrong_currencies[0]),
                py_str_repr(&self.currency)
            ));
        }

        // Build quota and budget maps.
        let mut quota_by_scope: FxHashMap<IdentityScope, FastQuota> =
            FxHashMap::with_capacity_and_hasher(quotas.len(), Default::default());
        for q in quotas {
            quota_by_scope.insert(
                q.scope,
                FastQuota {
                    limit: interner.intern_vec(&q.limit),
                    weight: q.weight,
                },
            );
        }
        let mut budget_by_scope: FxHashMap<IdentityScope, FastBudget> =
            FxHashMap::with_capacity_and_hasher(budgets.len(), Default::default());
        for b in budgets {
            budget_by_scope.insert(
                b.scope,
                FastBudget {
                    limit: b.limit,
                    spent: b.spent,
                    accelerator_hour_limits: interner.intern_vec(&b.accelerator_hour_limits),
                    accelerator_hours_spent: interner.intern_vec(&b.accelerator_hours_spent),
                    hard_limit: b.hard_limit,
                },
            );
        }

        let mut accounting =
            LeaseAccounting::new(fast_cells.len(), !budget_by_scope.is_empty(), self.prec);
        for lease in fast_leases {
            accounting.add(lease);
        }

        // Pre-intern workloads and group by priority band.
        let mut fast_workloads: Vec<FastWorkload> = Vec::with_capacity(workloads.len());
        let mut by_priority: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (idx, spec) in workloads.into_iter().enumerate() {
            let mut gangs = Vec::with_capacity(spec.gangs.len());
            let mut total_resources = FastVec::empty();
            for g in &spec.gangs {
                let rpr = interner.intern_vec(&g.resources_per_replica);
                let g_total = rpr.scale(&Dec::from_i64(g.replicas), self.prec);
                total_resources.add_assign(&g_total, self.prec);
                gangs.push(FastGang {
                    gang_id: g.gang_id.clone(),
                    replicas: g.replicas,
                    resources_per_replica: rpr,
                    required_topology: g.required_topology.clone(),
                });
            }
            let allocation_resources = match spec.worker_resource_scope {
                WorkerResourceScope::PerWorker => {
                    total_resources.scale(&Dec::from_u64(spec.worker_count as u64), self.prec)
                }
                WorkerResourceScope::AtomicCell => total_resources.clone(),
            };
            let scopes = spec.identity.scopes();
            by_priority[spec.priority.as_i32() as usize].push(idx);
            fast_workloads.push(FastWorkload {
                spec,
                gangs,
                total_resources,
                allocation_resources,
                scopes,
            });
        }

        let mut placements: Vec<PlacementDecision> = Vec::new();
        let mut preemptions: Vec<PreemptionPlan> = Vec::new();
        let mut infeasibilities: Vec<Infeasibility> = Vec::new();
        let mut considered_order: Vec<String> = Vec::with_capacity(fast_workloads.len());

        for priority_idx in (0..3).rev() {
            let band = &by_priority[priority_idx];
            if band.is_empty() {
                continue;
            }
            let mut queue = {
                let share_fn = |scope: &IdentityScope| {
                    weighted_dominant_share(
                        scope,
                        &accounting,
                        &quota_by_scope,
                        &aggregate_capacity,
                        self.prec,
                    )
                };
                HierarchicalDrfQueue::new(band, &fast_workloads, &share_fn)
            };

            while !queue.is_empty() {
                let w_idx = queue.pop();
                let workload = &fast_workloads[w_idx];
                considered_order.push(workload.spec.workload_id.clone());

                let decision = self.schedule_one(
                    workload,
                    &fast_cells,
                    alive_cells,
                    &accounting,
                    &quota_by_scope,
                    &budget_by_scope,
                    &interner,
                );

                match decision {
                    OneDecision::Placed { decision, leases } => {
                        placements.push(*decision);
                        for lease in leases {
                            accounting.add(lease);
                        }
                        let share_fn = |scope: &IdentityScope| {
                            weighted_dominant_share(
                                scope,
                                &accounting,
                                &quota_by_scope,
                                &aggregate_capacity,
                                self.prec,
                            )
                        };
                        queue.refresh_scopes(&workload.scopes, &share_fn);
                    }
                    OneDecision::Preempted {
                        plan,
                        replacement,
                        cell_idx,
                    } => {
                        preemptions.push(*plan);
                        accounting.add(*replacement);
                        let share_fn = |scope: &IdentityScope| {
                            weighted_dominant_share(
                                scope,
                                &accounting,
                                &quota_by_scope,
                                &aggregate_capacity,
                                self.prec,
                            )
                        };
                        queue.refresh_scopes(&workload.scopes, &share_fn);
                        if fast_cells[cell_idx].alive {
                            fast_cells[cell_idx].alive = false;
                            alive_cells -= 1;
                        }
                    }
                    OneDecision::Infeasible(infeasibility) => {
                        infeasibilities.push(infeasibility);
                    }
                }
            }
        }

        Ok(SchedulingResult {
            placements,
            preemptions,
            infeasibilities,
            considered_order,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_one(
        &self,
        workload: &FastWorkload,
        cells: &[FastCell],
        alive_cells: usize,
        accounting: &LeaseAccounting,
        quotas: &FxHashMap<IdentityScope, FastQuota>,
        budgets: &FxHashMap<IdentityScope, FastBudget>,
        interner: &ResourceInterner,
    ) -> OneDecision {
        if workload.spec.cell_group_count > 1 {
            return self.schedule_cell_group(
                workload,
                cells,
                alive_cells,
                accounting,
                quotas,
                budgets,
                interner,
            );
        }
        if workload.spec.placement == PlacementMode::Elastic {
            return self.schedule_elastic(
                workload,
                cells,
                alive_cells,
                accounting,
                quotas,
                budgets,
                interner,
            );
        }
        if alive_cells == 0 {
            return OneDecision::Infeasible(Infeasibility {
                workload_id: workload.spec.workload_id.clone(),
                code: InfeasibilityCode::NoCells,
                message: "no capacity cells are registered".to_string(),
                cells: Vec::new(),
            });
        }

        let requested = &workload.allocation_resources;
        let quota_failure =
            self.quota_infeasibility(workload, requested, accounting, quotas, &[], interner);

        let mut static_failures: Vec<CellInfeasibility> = Vec::new();
        let mut feasible_indices: Vec<usize> = Vec::new();
        for (cell_idx, cell) in cells.iter().enumerate() {
            if !cell.alive {
                continue;
            }
            if let Some(failure) = self.static_cell_failure(workload, requested, cell, true) {
                static_failures.push(failure);
            } else {
                feasible_indices.push(cell_idx);
            }
        }
        if feasible_indices.is_empty() {
            return OneDecision::Infeasible(summarize_static_failures(
                &workload.spec.workload_id,
                static_failures,
            ));
        }

        let duration_hours = Dec::from_i64(workload.spec.estimated_duration_seconds)
            .div(&Dec::from_i64(3600), self.prec);
        let resource_hours = requested.scale(&duration_hours, self.prec);
        let has_hard_budget = has_hard_budget_for_workload(&workload.scopes, budgets);

        let mut best_placement: Option<(PlacementScore, usize, Dec, Dec, Vec<i64>)> = None;
        let mut dynamic_failures: Vec<CellInfeasibility> = Vec::new();
        let mut budget_allowed_indices: Vec<usize> = Vec::new();

        for &cell_idx in &feasible_indices {
            let cell = &cells[cell_idx];
            let hourly_cost = requested.dot(&cell.unit_prices, self.prec);
            let reserved_cost = hourly_cost.mul(&duration_hours, self.prec);
            if has_hard_budget && !cell.declares_prices {
                dynamic_failures.push(CellInfeasibility {
                    cell_id: cell.cell.cell_id.clone(),
                    code: InfeasibilityCode::UnpricedCell,
                    message: "cell declares no unit prices at all, so its cost is unknown; a hard budget cannot be enforced against unknown prices".to_string(),
                });
                continue;
            }
            if !budgets.is_empty()
                && !self.budget_allows(
                    &workload.scopes,
                    &reserved_cost,
                    &resource_hours,
                    accounting,
                    budgets,
                )
            {
                dynamic_failures.push(CellInfeasibility {
                    cell_id: cell.cell.cell_id.clone(),
                    code: InfeasibilityCode::BudgetExceeded,
                    message: format!(
                        "reservation cost {} exceeds an ancestor budget",
                        reserved_cost.to_sci_string()
                    ),
                });
                continue;
            }
            budget_allowed_indices.push(cell_idx);

            let (busy_reason, chips) =
                self.cell_occupancy(workload, cell_idx, cell, accounting, interner);
            let cell_empty = !accounting.cell_has_leases(cell_idx);
            let remaining_owned;
            let remaining: &FastVec = if cell_empty {
                &cell.capacity
            } else {
                remaining_owned = accounting.remaining(cell_idx, &cell.capacity);
                &remaining_owned
            };

            if busy_reason.is_none() && requested.fits_within(remaining) && quota_failure.is_none()
            {
                let score = self.placement_score(
                    workload,
                    requested,
                    cell,
                    remaining,
                    reserved_cost.clone(),
                );
                let is_better = match &best_placement {
                    None => true,
                    Some((best_score, ..)) => score < *best_score,
                };
                if is_better {
                    best_placement = Some((score, cell_idx, hourly_cost, reserved_cost, chips));
                }
            } else {
                let (code, message) = if let Some(ref qf) = quota_failure {
                    (InfeasibilityCode::QuotaExceeded, qf.message.clone())
                } else if let Some(reason) = busy_reason {
                    (InfeasibilityCode::InsufficientCapacity, reason)
                } else {
                    let rem_exact = accounting.remaining(cell_idx, &cell.capacity);
                    (
                        InfeasibilityCode::InsufficientCapacity,
                        format!(
                            "gang requires {}, available {}",
                            interner.py_dict_repr(requested),
                            interner.py_dict_repr(&rem_exact)
                        ),
                    )
                };
                dynamic_failures.push(CellInfeasibility {
                    cell_id: cell.cell.cell_id.clone(),
                    code,
                    message,
                });
            }
        }

        if let Some((score, cell_idx, hourly_cost, reserved_cost, chips)) = best_placement {
            let cell = &cells[cell_idx];
            let lease = make_lease(
                &workload.spec,
                requested,
                &cell.cell.cell_id,
                hourly_cost,
                reserved_cost,
                &resource_hours,
                chips,
                interner,
            );
            let fast_lease = FastLease {
                lease: lease.clone(),
                cell_idx,
                resources: requested.clone(),
                resource_hours_reserved: resource_hours,
                scopes: workload.scopes.clone(),
            };
            return OneDecision::Placed {
                decision: Box::new(PlacementDecision {
                    workload_id: workload.spec.workload_id.clone(),
                    lease,
                    score,
                    member_leases: Vec::new(),
                }),
                leases: vec![fast_lease],
            };
        }

        // Preemption phase (chip shares never preempt).
        let mut best_preemption: Option<PreemptionCandidate> = None;
        let mut unsafe_preemption = false;
        if workload.spec.tpu_chip_count.is_none() {
            for &cell_idx in &budget_allowed_indices {
                let (candidate, is_unsafe) = self.preemption_candidate(
                    workload,
                    requested,
                    cell_idx,
                    &cells[cell_idx],
                    &duration_hours,
                    &resource_hours,
                    accounting,
                    quotas,
                    interner,
                );
                unsafe_preemption |= is_unsafe;
                if let Some(cand) = candidate {
                    let better = match &best_preemption {
                        None => true,
                        Some(prev) => cand.sort_key < prev.sort_key,
                    };
                    if better {
                        best_preemption = Some(cand);
                    }
                }
            }
        }
        if let Some(chosen) = best_preemption {
            let replacement = FastLease {
                lease: chosen.plan.replacement_lease.clone(),
                cell_idx: chosen.replacement_cell_idx,
                resources: chosen.replacement_resources,
                resource_hours_reserved: chosen.replacement_resource_hours,
                scopes: workload.scopes.clone(),
            };
            return OneDecision::Preempted {
                plan: Box::new(chosen.plan),
                replacement: Box::new(replacement),
                cell_idx: chosen.replacement_cell_idx,
            };
        }

        let (code, message) = if budget_allowed_indices.is_empty() {
            if !dynamic_failures.is_empty()
                && dynamic_failures
                    .iter()
                    .all(|f| f.code == InfeasibilityCode::UnpricedCell)
            {
                (
                    InfeasibilityCode::UnpricedCell,
                    "every feasible cell lacks declared prices entirely, so costs are unknown; hard budgets cannot be enforced against unknown prices".to_string(),
                )
            } else {
                (
                    InfeasibilityCode::BudgetExceeded,
                    "every feasible cell exceeds an ancestor budget".to_string(),
                )
            }
        } else if let Some(qf) = quota_failure {
            (InfeasibilityCode::QuotaExceeded, qf.message)
        } else if unsafe_preemption {
            (
                InfeasibilityCode::PreemptionUnsafe,
                "capacity exists only behind lower-priority leases that cannot be safely preempted"
                    .to_string(),
            )
        } else {
            (
                InfeasibilityCode::InsufficientCapacity,
                "no feasible cell has enough unleased or safely reclaimable capacity for the whole gang".to_string(),
            )
        };
        dynamic_failures.sort_by(|a, b| a.cell_id.cmp(&b.cell_id));
        OneDecision::Infeasible(Infeasibility {
            workload_id: workload.spec.workload_id.clone(),
            code,
            message,
            cells: dynamic_failures,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_elastic(
        &self,
        workload: &FastWorkload,
        cells: &[FastCell],
        alive_cells: usize,
        accounting: &LeaseAccounting,
        quotas: &FxHashMap<IdentityScope, FastQuota>,
        budgets: &FxHashMap<IdentityScope, FastBudget>,
        interner: &ResourceInterner,
    ) -> OneDecision {
        if workload.spec.worker_resource_scope != WorkerResourceScope::PerWorker {
            return OneDecision::Infeasible(Infeasibility {
                workload_id: workload.spec.workload_id.clone(),
                code: InfeasibilityCode::HardConstraint,
                message: "elastic placement requires a per-worker resource scope; a gang that encodes a whole atomic cell has no per-worker shape to pack".to_string(),
                cells: Vec::new(),
            });
        }
        if alive_cells == 0 {
            return OneDecision::Infeasible(Infeasibility {
                workload_id: workload.spec.workload_id.clone(),
                code: InfeasibilityCode::NoCells,
                message: "no capacity cells are registered".to_string(),
                cells: Vec::new(),
            });
        }

        let per_worker = &workload.total_resources;
        let need = workload.spec.worker_count;
        let requested_total = per_worker.scale(&Dec::from_u64(need as u64), self.prec);
        let quota_failure = self.quota_infeasibility(
            workload,
            &requested_total,
            accounting,
            quotas,
            &[],
            interner,
        );

        let duration_hours = Dec::from_i64(workload.spec.estimated_duration_seconds)
            .div(&Dec::from_i64(3600), self.prec);
        let has_hard_budget = has_hard_budget_for_workload(&workload.scopes, budgets);

        let mut static_failures: Vec<CellInfeasibility> = Vec::new();
        let mut dynamic_failures: Vec<CellInfeasibility> = Vec::new();
        let mut candidates: Vec<CandidatePack> = Vec::new();

        // Cache per_cell and resource_hours by cell worker_count to avoid repeated scaling across 10k cells.
        let mut per_cell_cache: FxHashMap<usize, (FastVec, FastVec)> = FxHashMap::default();

        for (cell_idx, cell) in cells.iter().enumerate() {
            if !cell.alive {
                continue;
            }
            let wc = cell.cell.worker_count;
            let (per_cell, _) = per_cell_cache.entry(wc).or_insert_with(|| {
                let pc = per_worker.scale(&Dec::from_u64(wc as u64), self.prec);
                let rh = pc.scale(&duration_hours, self.prec);
                (pc, rh)
            });
            if let Some(failure) = self.static_cell_failure(workload, per_cell, cell, false) {
                static_failures.push(failure);
                continue;
            }
            if wc > need {
                continue;
            }
            let exclusive_busy =
                cell.cell.exclusive_workloads && accounting.cell_has_leases(cell_idx);
            let cell_empty = !accounting.cell_has_leases(cell_idx);
            let remaining_owned;
            let remaining: &FastVec = if cell_empty {
                &cell.capacity
            } else {
                remaining_owned = accounting.remaining(cell_idx, &cell.capacity);
                &remaining_owned
            };
            if exclusive_busy || !per_cell.fits_within(remaining) {
                let message = if exclusive_busy {
                    "cell permits exactly one active workload".to_string()
                } else {
                    let rem_exact = accounting.remaining(cell_idx, &cell.capacity);
                    format!(
                        "packed workers require {}, available {}",
                        interner.py_dict_repr(per_cell),
                        interner.py_dict_repr(&rem_exact)
                    )
                };
                dynamic_failures.push(CellInfeasibility {
                    cell_id: cell.cell.cell_id.clone(),
                    code: InfeasibilityCode::InsufficientCapacity,
                    message,
                });
                continue;
            }
            let (per_cell_ref, resource_hours_ref) = &per_cell_cache[&wc];
            let hourly_cost = per_cell_ref.dot(&cell.unit_prices, self.prec);
            let reserved_cost = hourly_cost.mul(&duration_hours, self.prec);
            if has_hard_budget && !cell.declares_prices {
                dynamic_failures.push(CellInfeasibility {
                    cell_id: cell.cell.cell_id.clone(),
                    code: InfeasibilityCode::UnpricedCell,
                    message: "cell declares no unit prices at all, so its cost is unknown"
                        .to_string(),
                });
                continue;
            }
            let score = self.placement_score(
                workload,
                per_cell_ref,
                cell,
                remaining,
                reserved_cost.clone(),
            );
            candidates.push(CandidatePack {
                cell_idx,
                hourly_cost,
                reserved_cost,
                resource_hours: resource_hours_ref.clone(),
                score,
            });
        }

        if let Some(qf) = quota_failure {
            return OneDecision::Infeasible(qf);
        }

        candidates.sort_by(|a, b| {
            cells[b.cell_idx]
                .cell
                .worker_count
                .cmp(&cells[a.cell_idx].cell.worker_count)
                .then_with(|| a.score.cmp(&b.score))
                .then_with(|| {
                    cells[a.cell_idx]
                        .cell
                        .cell_id
                        .cmp(&cells[b.cell_idx].cell.cell_id)
                })
        });

        // DP 1: fewest-cell subset for every reachable worker total `0..=need`.
        // Candidates are grouped contiguously by descending width. For any width `w`,
        // at most `need / w` cells can ever participate in a subset summing to `<= need`,
        // so processing additional cells of width `w` is a mathematical no-op.
        let mut packs: Vec<Option<Vec<usize>>> = vec![None; need + 1];
        packs[0] = Some(Vec::new());
        let mut last_width = 0usize;
        let mut seen_this_width = 0usize;
        for (index, cand) in candidates.iter().enumerate() {
            let width = cells[cand.cell_idx].cell.worker_count;
            if width == last_width {
                seen_this_width += 1;
            } else {
                last_width = width;
                seen_this_width = 1;
            }
            if seen_this_width > need / width {
                continue;
            }
            for total in (0..=(need - width)).rev() {
                if let Some(ref members) = packs[total] {
                    let combined = total + width;
                    let replace = match &packs[combined] {
                        None => true,
                        Some(prev) => members.len() + 1 < prev.len(),
                    };
                    if replace {
                        let mut next = Vec::with_capacity(members.len() + 1);
                        next.extend_from_slice(members);
                        next.push(index);
                        packs[combined] = Some(next);
                    }
                }
            }
        }

        let packed = (0..=need).rev().find(|&t| packs[t].is_some()).unwrap_or(0);
        if packed < need {
            if candidates.is_empty() && !static_failures.is_empty() {
                return OneDecision::Infeasible(summarize_static_failures(
                    &workload.spec.workload_id,
                    static_failures,
                ));
            }
            let mut all_failures = static_failures;
            all_failures.extend(dynamic_failures);
            all_failures.sort_by(|a, b| a.cell_id.cmp(&b.cell_id));
            return OneDecision::Infeasible(Infeasibility {
                workload_id: workload.spec.workload_id.clone(),
                code: InfeasibilityCode::InsufficientCapacity,
                message: format!(
                    "elastic placement requires {need} workers; warm cells cover {packed} and no cell fits the remaining {}",
                    need - packed
                ),
                cells: all_failures,
            });
        }

        let mut selected_indices = packs[need].take().expect("packed == need");
        let mut total_reserved_cost = Dec::ZERO;
        let mut total_resource_hours = FastVec::empty();
        for &idx in &selected_indices {
            total_reserved_cost =
                total_reserved_cost.add(&candidates[idx].reserved_cost, self.prec);
            total_resource_hours.add_assign(&candidates[idx].resource_hours, self.prec);
        }

        if !budgets.is_empty()
            && !self.budget_allows(
                &workload.scopes,
                &total_reserved_cost,
                &total_resource_hours,
                accounting,
                budgets,
            )
        {
            // DP 2: cheapest pack at each `(total, count)`, then choose fewest affordable worlds.
            // Prune candidates of width `w` when `need / w` strictly-earlier candidates of the
            // same width already have cost `<= candidate.reserved_cost` (mathematically exact).
            let mut affordable: FxHashMap<(usize, usize), (Dec, Vec<usize>)> = FxHashMap::default();
            affordable.insert((0, 0), (Dec::ZERO, Vec::new()));
            let mut cheapest_by_width: FxHashMap<usize, BinaryHeap<Dec>> = FxHashMap::default();

            for (index, cand) in candidates.iter().enumerate() {
                let width = cells[cand.cell_idx].cell.worker_count;
                let max_useful = need / width;
                let heap = cheapest_by_width.entry(width).or_default();
                if heap.len() >= max_useful {
                    if let Some(worst) = heap.peek() {
                        if cand.reserved_cost >= *worst {
                            continue;
                        }
                    }
                    heap.pop();
                }
                heap.push(cand.reserved_cost.clone());

                let snapshot: AffordableSnapshot =
                    affordable.iter().map(|(&k, v)| (k, v.clone())).collect();
                for ((total, count), (cost, members)) in snapshot {
                    let combined = total + width;
                    if combined > need {
                        continue;
                    }
                    let key = (combined, count + 1);
                    let price = cost.add(&cand.reserved_cost, self.prec);
                    let better = match affordable.get(&key) {
                        None => true,
                        Some((prior_price, _)) => price < *prior_price,
                    };
                    if better {
                        let mut next = Vec::with_capacity(members.len() + 1);
                        next.extend_from_slice(&members);
                        next.push(index);
                        affordable.insert(key, (price, next));
                    }
                }
            }

            let mut alternatives: Vec<(usize, Dec, Vec<usize>)> = affordable
                .into_iter()
                .filter_map(|((total, count), (cost, members))| {
                    (total == need).then_some((count, cost, members))
                })
                .collect();
            alternatives.sort();

            let mut found = false;
            for (_count, cost, members) in alternatives {
                if self.budget_allows(
                    &workload.scopes,
                    &cost,
                    &total_resource_hours,
                    accounting,
                    budgets,
                ) {
                    selected_indices = members;
                    total_reserved_cost = cost;
                    found = true;
                    break;
                }
            }
            if !found {
                return OneDecision::Infeasible(Infeasibility {
                    workload_id: workload.spec.workload_id.clone(),
                    code: InfeasibilityCode::BudgetExceeded,
                    message: format!(
                        "elastic reservation cost {} exceeds an ancestor budget",
                        total_reserved_cost.to_sci_string()
                    ),
                    cells: Vec::new(),
                });
            }
        }

        let mut leases: Vec<CapacityLease> = Vec::with_capacity(selected_indices.len());
        let mut fast_leases: Vec<FastLease> = Vec::with_capacity(selected_indices.len());
        let mut cost_unknown = false;
        let mut total_waste = Dec::ZERO;
        for &idx in &selected_indices {
            let cand = &candidates[idx];
            let cell = &cells[cand.cell_idx];
            let per_cell = &per_cell_cache[&cell.cell.worker_count].0;
            cost_unknown |= cand.score.cost_unknown;
            total_waste = total_waste.add(&cand.score.fractional_waste, self.prec);
            let lease = make_lease(
                &workload.spec,
                per_cell,
                &cell.cell.cell_id,
                cand.hourly_cost.clone(),
                cand.reserved_cost.clone(),
                &cand.resource_hours,
                Vec::new(),
                interner,
            );
            fast_leases.push(FastLease {
                lease: lease.clone(),
                cell_idx: cand.cell_idx,
                resources: per_cell.clone(),
                resource_hours_reserved: cand.resource_hours.clone(),
                scopes: workload.scopes.clone(),
            });
            leases.push(lease);
        }
        let leader = &candidates[selected_indices[0]].score;
        let score = PlacementScore {
            preferred_cell_rank: leader.preferred_cell_rank,
            preferred_label_misses: leader.preferred_label_misses,
            route_priority: leader.route_priority,
            capacity_class_rank: leader.capacity_class_rank,
            startup_latency_seconds: leader.startup_latency_seconds,
            cost_unknown,
            estimated_cost: total_reserved_cost,
            fractional_waste: total_waste,
            cell_id: leader.cell_id.clone(),
        };
        let leader_lease = leases.remove(0);
        OneDecision::Placed {
            decision: Box::new(PlacementDecision {
                workload_id: workload.spec.workload_id.clone(),
                lease: leader_lease,
                score,
                member_leases: leases,
            }),
            leases: fast_leases,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_cell_group(
        &self,
        workload: &FastWorkload,
        cells: &[FastCell],
        alive_cells: usize,
        accounting: &LeaseAccounting,
        quotas: &FxHashMap<IdentityScope, FastQuota>,
        budgets: &FxHashMap<IdentityScope, FastBudget>,
        interner: &ResourceInterner,
    ) -> OneDecision {
        if alive_cells == 0 {
            return OneDecision::Infeasible(Infeasibility {
                workload_id: workload.spec.workload_id.clone(),
                code: InfeasibilityCode::NoCells,
                message: "no capacity cells are registered".to_string(),
                cells: Vec::new(),
            });
        }

        let group_count = workload.spec.cell_group_count;
        let requested = &workload.allocation_resources;
        let requested_total = requested.scale(&Dec::from_u64(group_count as u64), self.prec);
        let quota_failure = self.quota_infeasibility(
            workload,
            &requested_total,
            accounting,
            quotas,
            &[],
            interner,
        );

        let duration_hours = Dec::from_i64(workload.spec.estimated_duration_seconds)
            .div(&Dec::from_i64(3600), self.prec);
        let resource_hours = requested.scale(&duration_hours, self.prec);
        let has_hard_budget = has_hard_budget_for_workload(&workload.scopes, budgets);

        let mut static_failures: Vec<CellInfeasibility> = Vec::new();
        let mut dynamic_failures: Vec<CellInfeasibility> = Vec::new();
        let mut candidates: Vec<CandidatePack> = Vec::new();

        for (cell_idx, cell) in cells.iter().enumerate() {
            if !cell.alive {
                continue;
            }
            if let Some(failure) = self.static_cell_failure(workload, requested, cell, true) {
                static_failures.push(failure);
                continue;
            }
            let exclusive_busy =
                cell.cell.exclusive_workloads && accounting.cell_has_leases(cell_idx);
            let cell_empty = !accounting.cell_has_leases(cell_idx);
            let remaining_owned;
            let remaining: &FastVec = if cell_empty {
                &cell.capacity
            } else {
                remaining_owned = accounting.remaining(cell_idx, &cell.capacity);
                &remaining_owned
            };
            if exclusive_busy || !requested.fits_within(remaining) {
                let message = if exclusive_busy {
                    "cell permits exactly one active workload".to_string()
                } else {
                    let rem_exact = accounting.remaining(cell_idx, &cell.capacity);
                    format!(
                        "pod requires {}, available {}",
                        interner.py_dict_repr(requested),
                        interner.py_dict_repr(&rem_exact)
                    )
                };
                dynamic_failures.push(CellInfeasibility {
                    cell_id: cell.cell.cell_id.clone(),
                    code: InfeasibilityCode::InsufficientCapacity,
                    message,
                });
                continue;
            }
            let hourly_cost = requested.dot(&cell.unit_prices, self.prec);
            let reserved_cost = hourly_cost.mul(&duration_hours, self.prec);
            if has_hard_budget && !cell.declares_prices {
                dynamic_failures.push(CellInfeasibility {
                    cell_id: cell.cell.cell_id.clone(),
                    code: InfeasibilityCode::UnpricedCell,
                    message: "cell declares no unit prices at all, so its cost is unknown; a hard budget cannot be enforced against unknown prices".to_string(),
                });
                continue;
            }
            let score =
                self.placement_score(workload, requested, cell, remaining, reserved_cost.clone());
            candidates.push(CandidatePack {
                cell_idx,
                hourly_cost,
                reserved_cost,
                resource_hours: resource_hours.clone(),
                score,
            });
        }

        if let Some(qf) = quota_failure {
            return OneDecision::Infeasible(qf);
        }
        if candidates.len() < group_count {
            if candidates.is_empty() && !static_failures.is_empty() {
                return OneDecision::Infeasible(summarize_static_failures(
                    &workload.spec.workload_id,
                    static_failures,
                ));
            }
            if candidates.is_empty()
                && !dynamic_failures.is_empty()
                && dynamic_failures
                    .iter()
                    .all(|f| f.code == InfeasibilityCode::UnpricedCell)
            {
                dynamic_failures.sort_by(|a, b| a.cell_id.cmp(&b.cell_id));
                return OneDecision::Infeasible(Infeasibility {
                    workload_id: workload.spec.workload_id.clone(),
                    code: InfeasibilityCode::UnpricedCell,
                    message: "every feasible cell lacks declared prices entirely, so costs are unknown; hard budgets cannot be enforced against unknown prices".to_string(),
                    cells: dynamic_failures,
                });
            }
            let mut all_failures = static_failures;
            all_failures.extend(dynamic_failures);
            all_failures.sort_by(|a, b| a.cell_id.cmp(&b.cell_id));
            return OneDecision::Infeasible(Infeasibility {
                workload_id: workload.spec.workload_id.clone(),
                code: InfeasibilityCode::InsufficientCapacity,
                message: format!(
                    "pod group requires {group_count} distinct cells, but only {} are currently free",
                    candidates.len()
                ),
                cells: all_failures,
            });
        }

        candidates.sort_by(|a, b| a.score.cmp(&b.score));
        let mut selected_indices: Vec<usize> = (0..group_count).collect();
        let mut total_reserved_cost = Dec::ZERO;
        let mut total_resource_hours = FastVec::empty();
        for &idx in &selected_indices {
            total_reserved_cost =
                total_reserved_cost.add(&candidates[idx].reserved_cost, self.prec);
            total_resource_hours.add_assign(&candidates[idx].resource_hours, self.prec);
        }

        if !budgets.is_empty()
            && !self.budget_allows(
                &workload.scopes,
                &total_reserved_cost,
                &total_resource_hours,
                accounting,
                budgets,
            )
        {
            let mut picked: Vec<usize> = Vec::with_capacity(group_count);
            for index in 0..candidates.len() {
                let remaining_count = group_count - picked.len() - 1;
                let tail_len = candidates.len() - (index + 1);
                if tail_len < remaining_count {
                    break;
                }
                let mut completion_costs: Vec<&Dec> = candidates[index + 1..]
                    .iter()
                    .map(|c| &c.reserved_cost)
                    .collect();
                if remaining_count > 0 && remaining_count < completion_costs.len() {
                    completion_costs.select_nth_unstable(remaining_count);
                    completion_costs.truncate(remaining_count);
                    completion_costs.sort_unstable();
                } else {
                    completion_costs.sort_unstable();
                    completion_costs.truncate(remaining_count);
                }
                let mut completion_cost = Dec::ZERO;
                for &sel in &picked {
                    completion_cost =
                        completion_cost.add(&candidates[sel].reserved_cost, self.prec);
                }
                completion_cost = completion_cost.add(&candidates[index].reserved_cost, self.prec);
                for c in completion_costs {
                    completion_cost = completion_cost.add(c, self.prec);
                }
                if self.budget_allows(
                    &workload.scopes,
                    &completion_cost,
                    &total_resource_hours,
                    accounting,
                    budgets,
                ) {
                    picked.push(index);
                    if picked.len() == group_count {
                        break;
                    }
                }
            }
            if picked.len() != group_count {
                return OneDecision::Infeasible(Infeasibility {
                    workload_id: workload.spec.workload_id.clone(),
                    code: InfeasibilityCode::BudgetExceeded,
                    message: format!(
                        "pod group reservation cost {} exceeds an ancestor budget",
                        total_reserved_cost.to_sci_string()
                    ),
                    cells: Vec::new(),
                });
            }
            selected_indices = picked;
            total_reserved_cost = Dec::ZERO;
            for &idx in &selected_indices {
                total_reserved_cost =
                    total_reserved_cost.add(&candidates[idx].reserved_cost, self.prec);
            }
        }

        let mut leases: Vec<CapacityLease> = Vec::with_capacity(selected_indices.len());
        let mut fast_leases: Vec<FastLease> = Vec::with_capacity(selected_indices.len());
        let mut cost_unknown = false;
        let mut total_waste = Dec::ZERO;
        for &idx in &selected_indices {
            let cand = &candidates[idx];
            let cell = &cells[cand.cell_idx];
            cost_unknown |= cand.score.cost_unknown;
            total_waste = total_waste.add(&cand.score.fractional_waste, self.prec);
            let lease = make_lease(
                &workload.spec,
                requested,
                &cell.cell.cell_id,
                cand.hourly_cost.clone(),
                cand.reserved_cost.clone(),
                &cand.resource_hours,
                Vec::new(),
                interner,
            );
            fast_leases.push(FastLease {
                lease: lease.clone(),
                cell_idx: cand.cell_idx,
                resources: requested.clone(),
                resource_hours_reserved: cand.resource_hours.clone(),
                scopes: workload.scopes.clone(),
            });
            leases.push(lease);
        }
        let leader = &candidates[selected_indices[0]].score;
        let score = PlacementScore {
            preferred_cell_rank: leader.preferred_cell_rank,
            preferred_label_misses: leader.preferred_label_misses,
            route_priority: leader.route_priority,
            capacity_class_rank: leader.capacity_class_rank,
            startup_latency_seconds: leader.startup_latency_seconds,
            cost_unknown,
            estimated_cost: total_reserved_cost,
            fractional_waste: total_waste,
            cell_id: leader.cell_id.clone(),
        };
        let leader_lease = leases.remove(0);
        OneDecision::Placed {
            decision: Box::new(PlacementDecision {
                workload_id: workload.spec.workload_id.clone(),
                lease: leader_lease,
                score,
                member_leases: leases,
            }),
            leases: fast_leases,
        }
    }

    fn static_cell_failure(
        &self,
        workload: &FastWorkload,
        requested: &FastVec,
        cell: &FastCell,
        require_worker_count_equality: bool,
    ) -> Option<CellInfeasibility> {
        let c = &cell.cell;
        let w = &workload.spec;
        if !c.enabled {
            return Some(CellInfeasibility {
                cell_id: c.cell_id.clone(),
                code: InfeasibilityCode::HardConstraint,
                message: "cell is disabled".to_string(),
            });
        }
        if w.tpu_chip_count.is_some() && (!c.chip_sharing || c.chips_per_host.is_none()) {
            return Some(CellInfeasibility {
                cell_id: c.cell_id.clone(),
                code: InfeasibilityCode::HardConstraint,
                message:
                    "cell does not allow TPU chip sharing (set chip_sharing: true on its pool)"
                        .to_string(),
            });
        }
        if require_worker_count_equality && w.worker_count != c.worker_count {
            return Some(CellInfeasibility {
                cell_id: c.cell_id.clone(),
                code: InfeasibilityCode::HardConstraint,
                message: format!(
                    "atomic worker count {} does not match workload worker count {}",
                    c.worker_count, w.worker_count
                ),
            });
        }
        if let Some(ref owner) = c.autoscale_request_workload_id {
            if owner != &w.workload_id {
                return Some(CellInfeasibility {
                    cell_id: c.cell_id.clone(),
                    code: InfeasibilityCode::HardConstraint,
                    message: "cell is reserved for another autoscale request".to_string(),
                });
            }
        }
        if let Some(ref rt) = w.runtime {
            if !c.runtimes.contains(rt) {
                return Some(CellInfeasibility {
                    cell_id: c.cell_id.clone(),
                    code: InfeasibilityCode::RuntimeUnsupported,
                    message: format!("runtime {} is not supported", py_str_repr(rt)),
                });
            }
        }
        if (w.allowed_capacity_classes_mask & c.capacity_class.bit()) == 0 {
            return Some(CellInfeasibility {
                cell_id: c.cell_id.clone(),
                code: InfeasibilityCode::CapacityClassMismatch,
                message: format!(
                    "capacity class {} is not allowed",
                    py_str_repr(c.capacity_class.as_str())
                ),
            });
        }

        if !w.required_labels.is_empty() {
            let mut missing: Vec<(&str, &str)> = Vec::new();
            for (k, v) in &w.required_labels {
                if cell.label(k) != Some(v.as_str()) {
                    missing.push((k.as_str(), v.as_str()));
                }
            }
            if !missing.is_empty() {
                let items = missing
                    .iter()
                    .map(|(k, v)| format!("({}, {})", py_str_repr(k), py_str_repr(v)))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Some(CellInfeasibility {
                    cell_id: c.cell_id.clone(),
                    code: InfeasibilityCode::HardConstraint,
                    message: format!("required labels do not match: [{items}]"),
                });
            }
        }

        if !w.allowed_label_combinations.is_empty() {
            let any_match = w
                .allowed_label_combinations
                .iter()
                .any(|combo| combo.iter().all(|(k, v)| cell.label(k) == Some(v.as_str())));
            if !any_match {
                return Some(CellInfeasibility {
                    cell_id: c.cell_id.clone(),
                    code: InfeasibilityCode::HardConstraint,
                    message: "cell does not match an allowed label combination".to_string(),
                });
            }
        }

        if !w.allowed_label_values.is_empty() || !w.denied_label_values.is_empty() {
            let mut disallowed: Vec<(&str, Option<&str>, &[String])> = Vec::new();
            for (k, vals) in &w.allowed_label_values {
                let actual = cell.label(k);
                let ok = actual.is_some_and(|a| vals.iter().any(|v| v == a));
                if !ok {
                    disallowed.push((k.as_str(), actual, vals.as_slice()));
                }
            }
            let mut denied: Vec<(&str, &str)> = Vec::new();
            for (k, vals) in &w.denied_label_values {
                if let Some(actual) = cell.label(k) {
                    if vals.iter().any(|v| v == actual) {
                        denied.push((k.as_str(), actual));
                    }
                }
            }
            if !disallowed.is_empty() || !denied.is_empty() {
                let disallowed_str = disallowed
                    .iter()
                    .map(|(k, actual, vals)| {
                        let a_str = actual.map_or_else(|| "None".to_string(), py_str_repr);
                        let vals_inner = vals
                            .iter()
                            .map(|v| py_str_repr(v))
                            .collect::<Vec<_>>()
                            .join(", ");
                        let tuple_str = if vals.len() == 1 {
                            format!("({vals_inner},)")
                        } else {
                            format!("({vals_inner})")
                        };
                        format!("({}, {a_str}, {tuple_str})", py_str_repr(k))
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                let denied_str = denied
                    .iter()
                    .map(|(k, a)| format!("({}, {})", py_str_repr(k), py_str_repr(a)))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Some(CellInfeasibility {
                    cell_id: c.cell_id.clone(),
                    code: InfeasibilityCode::HardConstraint,
                    message: format!(
                        "cell violates allowed or denied label policy: allowed=[{disallowed_str}], denied=[{denied_str}]"
                    ),
                });
            }
        }

        for gang in &workload.gangs {
            if let Some(max_r) = c.max_gang_replicas {
                if gang.replicas > max_r {
                    return Some(CellInfeasibility {
                        cell_id: c.cell_id.clone(),
                        code: InfeasibilityCode::ReplicaCountUnsupported,
                        message: format!(
                            "gang {} has {} replicas; cell supports at most {max_r}",
                            py_str_repr(&gang.gang_id),
                            gang.replicas
                        ),
                    });
                }
            }
            if !gang.required_topology.is_empty() {
                let mut mismatch: Vec<(&str, &str)> = Vec::new();
                for (k, v) in &gang.required_topology {
                    if cell.topology_val(k) != Some(v.as_str()) {
                        mismatch.push((k.as_str(), v.as_str()));
                    }
                }
                if !mismatch.is_empty() {
                    let items = mismatch
                        .iter()
                        .map(|(k, v)| format!("({}, {})", py_str_repr(k), py_str_repr(v)))
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Some(CellInfeasibility {
                        cell_id: c.cell_id.clone(),
                        code: InfeasibilityCode::TopologyMismatch,
                        message: format!(
                            "gang {} topology does not match: [{items}]",
                            py_str_repr(&gang.gang_id)
                        ),
                    });
                }
            }
            if let Some(ref max_rep) = cell.max_replica_resources {
                if !gang.resources_per_replica.fits_within(max_rep) {
                    return Some(CellInfeasibility {
                        cell_id: c.cell_id.clone(),
                        code: InfeasibilityCode::ReplicaTooLarge,
                        message: format!(
                            "gang {} has a replica larger than the cell's placement unit",
                            py_str_repr(&gang.gang_id)
                        ),
                    });
                }
            }
        }

        if !requested.fits_within(&cell.capacity) {
            return Some(CellInfeasibility {
                cell_id: c.cell_id.clone(),
                code: InfeasibilityCode::InsufficientCapacity,
                message: "the whole gang is larger than the cell's total capacity".to_string(),
            });
        }
        None
    }

    fn quota_infeasibility(
        &self,
        workload: &FastWorkload,
        requested: &FastVec,
        accounting: &LeaseAccounting,
        quotas: &FxHashMap<IdentityScope, FastQuota>,
        victims: &[usize],
        interner: &ResourceInterner,
    ) -> Option<Infeasibility> {
        if quotas.is_empty() {
            return None;
        }
        for scope in &workload.scopes {
            let Some(quota) = quotas.get(scope) else {
                continue;
            };
            let mut reclaimed = FastVec::empty();
            for &v_idx in victims {
                let victim = &accounting.leases[v_idx];
                if victim.scopes.iter().any(|s| s == scope) {
                    reclaimed.add_assign(&victim.resources, self.prec);
                }
            }
            let current = accounting.usage(scope);
            let after_reclaim = match current {
                Some(u) => u.sub(&reclaimed, self.prec),
                None => FastVec::empty().sub(&reclaimed, self.prec),
            };
            let projected = after_reclaim.add(requested, self.prec);
            if !projected.within_limits(&quota.limit) {
                return Some(Infeasibility {
                    workload_id: workload.spec.workload_id.clone(),
                    code: InfeasibilityCode::QuotaExceeded,
                    message: format!(
                        "projected usage {} exceeds quota at {}",
                        interner.py_dict_repr(&projected),
                        scope.py_repr()
                    ),
                    cells: Vec::new(),
                });
            }
        }
        None
    }

    fn budget_allows(
        &self,
        scopes: &[IdentityScope; 3],
        reserved_cost: &Dec,
        resource_hours: &FastVec,
        accounting: &LeaseAccounting,
        budgets: &FxHashMap<IdentityScope, FastBudget>,
    ) -> bool {
        for scope in scopes {
            let Some(budget) = budgets.get(scope) else {
                continue;
            };
            if !budget.hard_limit {
                continue;
            }
            let existing = accounting.reserved_cost(scope);
            let projected_cost = budget
                .spent
                .add(existing, self.prec)
                .add(reserved_cost, self.prec);
            if projected_cost > budget.limit {
                return false;
            }
            if !budget.accelerator_hour_limits.is_empty() {
                let existing_hours = accounting.resource_hours(scope);
                let mut projected_hours = match existing_hours {
                    Some(eh) => budget.accelerator_hours_spent.add(eh, self.prec),
                    None => budget
                        .accelerator_hours_spent
                        .add(&FastVec::empty(), self.prec),
                };
                projected_hours.add_assign(resource_hours, self.prec);
                if !projected_hours.within_limits(&budget.accelerator_hour_limits) {
                    return false;
                }
            }
        }
        true
    }

    fn cell_occupancy(
        &self,
        workload: &FastWorkload,
        cell_idx: usize,
        cell: &FastCell,
        accounting: &LeaseAccounting,
        interner: &ResourceInterner,
    ) -> (Option<String>, Vec<i64>) {
        let leases = accounting.leases_for_cell(cell_idx);
        let Some(chip_count) = workload.spec.tpu_chip_count else {
            if cell.cell.exclusive_workloads && !leases.is_empty() {
                return (
                    Some("cell permits exactly one active workload".to_string()),
                    Vec::new(),
                );
            }
            return (None, Vec::new());
        };

        if leases
            .iter()
            .any(|&idx| accounting.leases[idx].lease.tpu_chips.is_empty())
        {
            return (
                Some("cell is held whole by another workload".to_string()),
                Vec::new(),
            );
        }
        let Some(chips_per_host) = cell.cell.chips_per_host else {
            return (
                Some("cell does not allow TPU chip sharing".to_string()),
                Vec::new(),
            );
        };
        let total = interner
            .tpu_id()
            .and_then(|id| cell.capacity.get(id))
            .map_or(0, Dec::to_i64_trunc);
        let mut used: FxHashSet<i64> = FxHashSet::default();
        for &idx in leases {
            for &chip in &accounting.leases[idx].lease.tpu_chips {
                used.insert(chip);
            }
        }
        let free: FxHashSet<i64> = (0..total).filter(|c| !used.contains(c)).collect();
        if let Some(chips) = pick_chips(
            &free,
            chip_count,
            workload.spec.tpu_chip_indexes.as_deref(),
            total,
            chips_per_host,
        ) {
            return (None, chips);
        }
        if let Some(ref indexes) = workload.spec.tpu_chip_indexes {
            let mut held: Vec<i64> = indexes
                .iter()
                .copied()
                .filter(|c| used.contains(c))
                .collect();
            held.sort_unstable();
            held.dedup();
            return (
                Some(format!("TPU chips {held:?} are held by another workload")),
                Vec::new(),
            );
        }
        (
            Some(format!("no host has {chip_count} free TPU chips")),
            Vec::new(),
        )
    }

    fn placement_score(
        &self,
        workload: &FastWorkload,
        requested: &FastVec,
        cell: &FastCell,
        remaining_before: &FastVec,
        estimated_cost: Dec,
    ) -> PlacementScore {
        let w = &workload.spec;
        let preferred_cell_rank = if w.preferred_cells.is_empty() {
            0
        } else {
            w.preferred_cells
                .iter()
                .position(|id| id == &cell.cell.cell_id)
                .unwrap_or(w.preferred_cells.len())
        };
        let preferred_label_misses = w
            .preferred_labels
            .iter()
            .filter(|(k, v)| cell.label(k) != Some(v.as_str()))
            .count();
        let capacity_class_rank = w
            .capacity_class_preference
            .iter()
            .position(|&cc| cc == cell.cell.capacity_class)
            .unwrap_or(w.capacity_class_preference.len());

        let mut fractional_waste = Dec::ZERO;
        for (id, cap) in &cell.capacity.items {
            if !cap.is_positive() {
                continue;
            }
            let rem = remaining_before.get(*id).unwrap_or(&Dec::ZERO);
            let req = requested.get(*id).unwrap_or(&Dec::ZERO);
            let after = rem.sub(req, self.prec);
            let frac = after.div(cap, self.prec);
            fractional_waste = fractional_waste.add(&frac, self.prec);
        }

        PlacementScore {
            preferred_cell_rank,
            preferred_label_misses,
            route_priority: cell.cell.route_priority,
            capacity_class_rank,
            startup_latency_seconds: cell.cell.startup_latency_seconds,
            cost_unknown: !cell.unit_prices.prices_cover(requested),
            estimated_cost,
            fractional_waste,
            cell_id: cell.cell.cell_id.clone(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn preemption_candidate(
        &self,
        workload: &FastWorkload,
        requested: &FastVec,
        cell_idx: usize,
        cell: &FastCell,
        duration_hours: &Dec,
        resource_hours: &FastVec,
        accounting: &LeaseAccounting,
        quotas: &FxHashMap<IdentityScope, FastQuota>,
        interner: &ResourceInterner,
    ) -> (Option<PreemptionCandidate>, bool) {
        let cell_leases = accounting.leases_for_cell(cell_idx);
        let exclusive_busy = cell.cell.exclusive_workloads && !cell_leases.is_empty();
        let remaining = if exclusive_busy {
            FastVec::empty()
        } else {
            accounting.remaining(cell_idx, &cell.capacity)
        };
        let deficit = compute_deficit(requested, &remaining, self.prec);

        let lower_priority: Vec<usize> = cell_leases
            .iter()
            .copied()
            .filter(|&idx| {
                let l = &accounting.leases[idx].lease;
                l.priority < workload.spec.priority && l.revocable
            })
            .collect();

        let mut eligible: Vec<(VictimSortKey, usize)> = lower_priority
            .iter()
            .copied()
            .filter(|&idx| victim_eligible(&accounting.leases[idx].lease, workload.spec.priority))
            .map(|idx| {
                let key = victim_sort_key(&accounting.leases[idx], &deficit, self.prec);
                (key, idx)
            })
            .collect();
        eligible.sort_by(|a, b| a.0.cmp(&b.0));

        let mut reclaimed = FastVec::empty();
        let mut selected: Vec<usize> = Vec::new();
        let mut chosen_ids: FxHashSet<&str> = FxHashSet::default();
        let mut selected_here = 0usize;

        for (_, lease_idx) in &eligible {
            let lease = &accounting.leases[*lease_idx];
            if chosen_ids.contains(lease.lease.lease_id.as_str()) {
                continue;
            }
            // All same-attempt sibling leases of this workload form one atomic gang.
            let siblings: Vec<usize> = accounting
                .leases_for_workload(&lease.lease.workload_id)
                .iter()
                .copied()
                .filter(|&s_idx| accounting.leases[s_idx].lease.attempt == lease.lease.attempt)
                .collect();
            if siblings.iter().any(|&s_idx| {
                !victim_eligible(&accounting.leases[s_idx].lease, workload.spec.priority)
            }) {
                continue;
            }
            for s_idx in siblings {
                let sib = &accounting.leases[s_idx];
                if !chosen_ids.insert(sib.lease.lease_id.as_str()) {
                    continue;
                }
                selected.push(s_idx);
                if sib.cell_idx == cell_idx {
                    reclaimed.add_assign(&sib.resources, self.prec);
                    selected_here += 1;
                }
            }
            let available_after = remaining.add(&reclaimed, self.prec);
            if (!exclusive_busy || selected_here == cell_leases.len())
                && requested.fits_within(&available_after)
                && self
                    .quota_infeasibility(
                        workload, requested, accounting, quotas, &selected, interner,
                    )
                    .is_none()
            {
                break;
            }
        }

        let available_after = remaining.add(&reclaimed, self.prec);
        let quota_satisfied = self
            .quota_infeasibility(workload, requested, accounting, quotas, &selected, interner)
            .is_none();
        let replacement_fits = requested.fits_within(&available_after)
            && (!exclusive_busy || selected_here == cell_leases.len());

        if !replacement_fits || !quota_satisfied {
            let mut all_reclaimable = FastVec::empty();
            for &idx in &lower_priority {
                all_reclaimable.add_assign(&accounting.leases[idx].resources, self.prec);
            }
            let total_avail = remaining.add(&all_reclaimable, self.prec);
            let is_unsafe = requested.fits_within(&total_avail)
                && (!exclusive_busy || lower_priority.len() == cell_leases.len())
                && self
                    .quota_infeasibility(
                        workload,
                        requested,
                        accounting,
                        quotas,
                        &lower_priority,
                        interner,
                    )
                    .is_none()
                && eligible.len() < lower_priority.len();
            return (None, is_unsafe);
        }

        let mut victim_actions: Vec<PreemptionVictim> = Vec::with_capacity(selected.len());
        let mut victim_priority_sum: i64 = 0;
        let mut victim_lease_ids: Vec<String> = Vec::with_capacity(selected.len());
        for &idx in &selected {
            let l = &accounting.leases[idx].lease;
            victim_priority_sum += l.priority.as_i32() as i64;
            victim_lease_ids.push(l.lease_id.clone());
            victim_actions.push(PreemptionVictim {
                lease_id: l.lease_id.clone(),
                workload_id: l.workload_id.clone(),
                action: if l.checkpoint_policy.checkpointable() {
                    PreemptionActionKind::CheckpointAndStop
                } else {
                    PreemptionActionKind::Terminate
                },
                grace_period_seconds: l.checkpoint_policy.grace_period_seconds,
            });
        }

        let hourly_cost = requested.dot(&cell.unit_prices, self.prec);
        let reserved_cost = hourly_cost.mul(duration_hours, self.prec);
        let replacement_lease = make_lease(
            &workload.spec,
            requested,
            &cell.cell.cell_id,
            hourly_cost,
            reserved_cost.clone(),
            resource_hours,
            Vec::new(),
            interner,
        );
        let score =
            self.placement_score(workload, requested, cell, &available_after, reserved_cost);
        let sort_key = PreemptionSortKey {
            preferred_cell_rank: score.preferred_cell_rank,
            preferred_label_misses: score.preferred_label_misses,
            route_priority: score.route_priority,
            capacity_class_rank: score.capacity_class_rank,
            startup_latency_seconds: score.startup_latency_seconds,
            cost_unknown: score.cost_unknown,
            estimated_cost: score.estimated_cost.clone(),
            victim_priority_sum,
            victim_count: selected.len(),
            fractional_waste: score.fractional_waste.clone(),
            victim_lease_ids,
            cell_id: score.cell_id.clone(),
        };
        let plan = PreemptionPlan {
            workload_id: workload.spec.workload_id.clone(),
            cell_id: cell.cell.cell_id.clone(),
            victims: victim_actions,
            replacement_lease,
            score,
        };
        (
            Some(PreemptionCandidate {
                plan,
                replacement_cell_idx: cell_idx,
                replacement_resources: requested.clone(),
                replacement_resource_hours: resource_hours.clone(),
                sort_key,
            }),
            false,
        )
    }
}

fn weighted_dominant_share(
    scope: &IdentityScope,
    accounting: &LeaseAccounting,
    quotas: &FxHashMap<IdentityScope, FastQuota>,
    aggregate_capacity: &FastVec,
    prec: usize,
) -> Dec {
    let Some(usage) = accounting.usage(scope) else {
        return Dec::ZERO;
    };
    if let Some(quota) = quotas.get(scope) {
        let denominator = aggregate_capacity.overlay(&quota.limit);
        usage
            .dominant_share(&denominator, prec)
            .div(&quota.weight, prec)
    } else {
        usage.dominant_share(aggregate_capacity, prec)
    }
}

fn has_hard_budget_for_workload(
    scopes: &[IdentityScope; 3],
    budgets: &FxHashMap<IdentityScope, FastBudget>,
) -> bool {
    if budgets.is_empty() {
        return false;
    }
    scopes
        .iter()
        .any(|s| budgets.get(s).is_some_and(|b| b.hard_limit))
}

fn summarize_static_failures(workload_id: &str, failures: Vec<CellInfeasibility>) -> Infeasibility {
    let first_code = failures[0].code;
    let all_same = failures.iter().all(|f| f.code == first_code);
    Infeasibility {
        workload_id: workload_id.to_string(),
        code: if all_same {
            first_code
        } else {
            InfeasibilityCode::HardConstraint
        },
        message: "no cell satisfies all hard workload constraints".to_string(),
        cells: failures,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_lease(
    workload: &WorkloadSpec,
    requested: &FastVec,
    cell_id: &str,
    hourly_cost: Dec,
    reserved_cost: Dec,
    resource_hours: &FastVec,
    tpu_chips: Vec<i64>,
    interner: &ResourceInterner,
) -> CapacityLease {
    CapacityLease {
        lease_id: make_lease_id(
            &workload.workload_id,
            workload.attempt,
            workload.generation,
            cell_id,
        ),
        workload_id: workload.workload_id.clone(),
        attempt: workload.attempt,
        identity: workload.identity.clone(),
        cell_id: cell_id.to_string(),
        resources: interner.materialize(requested),
        priority: workload.priority,
        hourly_cost,
        reserved_cost,
        resource_hours_reserved: interner.materialize(resource_hours),
        checkpoint_policy: workload.checkpoint_policy.clone(),
        revocable: workload.revocable,
        fencing_epoch: 0,
        tpu_chips,
    }
}

fn victim_eligible(lease: &CapacityLease, priority: PriorityBand) -> bool {
    lease.priority < priority
        && lease.revocable
        && (lease.checkpoint_policy.checkpointable()
            || lease.checkpoint_policy.allow_forced_termination)
}

fn compute_deficit(requested: &FastVec, available: &FastVec, prec: usize) -> FastVec {
    let mut items = smallvec::SmallVec::with_capacity(requested.items.len());
    for (id, qty) in &requested.items {
        let avail = available.get(*id).unwrap_or(&Dec::ZERO);
        let diff = qty.sub(avail, prec);
        items.push((*id, if diff.is_negative() { Dec::ZERO } else { diff }));
    }
    FastVec { items }
}

fn victim_sort_key(lease: &FastLease, deficit: &FastVec, prec: usize) -> VictimSortKey {
    let mut coverage = Dec::ZERO;
    for (id, qty) in &deficit.items {
        if !qty.is_positive() {
            continue;
        }
        let held = lease.resources.get(*id).unwrap_or(&Dec::ZERO);
        let covered = if held < qty { held } else { qty };
        let ratio = covered.div(qty, prec);
        coverage = coverage.add(&ratio, prec);
    }
    let action_rank = if lease.lease.checkpoint_policy.checkpointable() {
        0
    } else {
        1
    };
    VictimSortKey {
        priority: lease.lease.priority.as_i32(),
        action_rank,
        neg_coverage: coverage.neg(),
        grace_period_seconds: lease.lease.checkpoint_policy.grace_period_seconds,
        reserved_cost: lease.lease.reserved_cost.clone(),
        lease_id: lease.lease.lease_id.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        CapacityClass, CheckpointMode, CheckpointPolicy, ResourceGang, ResourceVector,
        WorkloadIdentity,
    };

    fn rv(pairs: &[(&str, &str)]) -> ResourceVector {
        ResourceVector::new(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), Dec::parse(v).unwrap()))
                .collect(),
        )
    }

    fn base_cell(id: &str, cpu: &str, worker_count: usize) -> CapacityCell {
        let mut runtimes = FxHashSet::default();
        runtimes.insert("eyvan-native".to_string());
        CapacityCell {
            cell_id: id.to_string(),
            capacity: rv(&[("cpu", cpu)]),
            capacity_class: CapacityClass::OnDemand,
            labels: Vec::new(),
            topology: Vec::new(),
            runtimes,
            unit_prices: rv(&[("cpu", "1")]),
            route_priority: 0,
            startup_latency_seconds: 0,
            max_replica_resources: None,
            max_gang_replicas: None,
            exclusive_workloads: false,
            autoscale_request_workload_id: None,
            enabled: true,
            worker_count,
            chip_sharing: false,
            chips_per_host: None,
        }
    }

    fn base_workload(id: &str, cpu: &str, priority: PriorityBand) -> WorkloadSpec {
        WorkloadSpec {
            workload_id: id.to_string(),
            identity: WorkloadIdentity::new("tenant", "project", "user"),
            gangs: vec![ResourceGang {
                gang_id: "workers".to_string(),
                replicas: 1,
                resources_per_replica: rv(&[("cpu", cpu)]),
                required_topology: Vec::new(),
            }],
            priority,
            attempt: 1,
            generation: 1,
            queue_position: 0,
            runtime: None,
            required_labels: Vec::new(),
            preferred_labels: Vec::new(),
            allowed_label_values: Vec::new(),
            denied_label_values: Vec::new(),
            preferred_cells: Vec::new(),
            allowed_capacity_classes_mask: 0b1111,
            capacity_class_preference: vec![
                CapacityClass::Reserved,
                CapacityClass::OnDemand,
                CapacityClass::Spot,
                CapacityClass::FlexStart,
            ],
            checkpoint_policy: CheckpointPolicy::default(),
            estimated_duration_seconds: 3600,
            revocable: true,
            cell_group_count: 1,
            worker_count: 1,
            worker_resource_scope: WorkerResourceScope::AtomicCell,
            placement: PlacementMode::Atomic,
            allowed_label_combinations: Vec::new(),
            tpu_chip_count: None,
            tpu_chip_indexes: None,
        }
    }

    #[test]
    fn priority_bands_and_determinism() {
        let sched = Scheduler::new("USD", 28).unwrap();
        let workloads = vec![
            base_workload("batch", "1", PriorityBand::Batch),
            base_workload("prod", "1", PriorityBand::Production),
            base_workload("interactive", "1", PriorityBand::Interactive),
        ];
        let cells = vec![base_cell("z-cell", "2", 1), base_cell("a-cell", "2", 1)];
        let res = sched
            .schedule(workloads, cells, Vec::new(), Vec::new(), Vec::new())
            .unwrap();
        assert_eq!(res.considered_order, vec!["prod", "interactive", "batch"]);
        assert_eq!(res.placements.len(), 3);
        assert_eq!(res.placements[0].lease.cell_id, "a-cell");
    }

    #[test]
    fn elastic_dp_finds_exact_fewest_worlds_and_budget_fallback() {
        let sched = Scheduler::new("USD", 28).unwrap();
        let mut wl = base_workload("pack", "8", PriorityBand::Interactive);
        wl.worker_count = 4;
        wl.worker_resource_scope = WorkerResourceScope::PerWorker;
        wl.placement = PlacementMode::Elastic;

        // 3+2+2 -> must choose 2+2
        let cells = vec![
            base_cell("c0", "24", 3),
            base_cell("c1", "16", 2),
            base_cell("c2", "16", 2),
        ];
        let res = sched
            .schedule(vec![wl.clone()], cells, Vec::new(), Vec::new(), Vec::new())
            .unwrap();
        assert_eq!(res.placements.len(), 1);
        let chosen: Vec<&str> = std::iter::once(res.placements[0].lease.cell_id.as_str())
            .chain(
                res.placements[0]
                    .member_leases
                    .iter()
                    .map(|l| l.cell_id.as_str()),
            )
            .collect();
        assert_eq!(chosen, vec!["c1", "c2"]);

        // Budget fallback: 4-worker cell is too expensive, 2+2 is affordable.
        let mut expensive = base_cell("expensive", "32", 4);
        expensive.unit_prices = rv(&[("cpu", "10")]);
        let mut cheap_a = base_cell("cheap-a", "16", 2);
        cheap_a.unit_prices = rv(&[("cpu", "1")]);
        let mut cheap_b = base_cell("cheap-b", "16", 2);
        cheap_b.unit_prices = rv(&[("cpu", "1")]);
        let budget = Budget {
            scope: IdentityScope::tenant("tenant"),
            limit: Dec::parse("40").unwrap(),
            spent: Dec::ZERO,
            currency: "USD".to_string(),
            accelerator_hour_limits: ResourceVector::default(),
            accelerator_hours_spent: ResourceVector::default(),
            hard_limit: true,
        };
        let res2 = sched
            .schedule(
                vec![wl],
                vec![expensive, cheap_a, cheap_b],
                Vec::new(),
                Vec::new(),
                vec![budget],
            )
            .unwrap();
        assert_eq!(res2.placements.len(), 1);
        let chosen2: Vec<&str> = std::iter::once(res2.placements[0].lease.cell_id.as_str())
            .chain(
                res2.placements[0]
                    .member_leases
                    .iter()
                    .map(|l| l.cell_id.as_str()),
            )
            .collect();
        assert_eq!(chosen2, vec!["cheap-a", "cheap-b"]);
    }

    #[test]
    fn gang_preemption_is_atomic() {
        let sched = Scheduler::new("USD", 28).unwrap();
        let make_member = |lid: &str, cid: &str, revocable: bool| CapacityLease {
            lease_id: lid.to_string(),
            workload_id: "gang".to_string(),
            attempt: 1,
            identity: WorkloadIdentity::new("tenant", "project", "user"),
            cell_id: cid.to_string(),
            resources: rv(&[("cpu", "8")]),
            priority: PriorityBand::Batch,
            hourly_cost: Dec::ZERO,
            reserved_cost: Dec::ZERO,
            resource_hours_reserved: ResourceVector::default(),
            checkpoint_policy: CheckpointPolicy {
                mode: CheckpointMode::None,
                grace_period_seconds: 0,
                checkpoint_interval_seconds: None,
                allow_forced_termination: true,
            },
            revocable,
            fencing_epoch: 0,
            tpu_chips: Vec::new(),
        };
        let urgent = base_workload("urgent", "8", PriorityBand::Production);
        let cells = vec![base_cell("cell-a", "8", 1), base_cell("cell-b", "8", 1)];

        // Both revocable -> both preempted atomically
        let res = sched
            .schedule(
                vec![urgent.clone()],
                cells.clone(),
                vec![
                    make_member("l-a", "cell-a", true),
                    make_member("l-b", "cell-b", true),
                ],
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
        assert_eq!(res.preemptions.len(), 1);
        let victim_ids: Vec<&str> = res.preemptions[0]
            .victims
            .iter()
            .map(|v| v.lease_id.as_str())
            .collect();
        assert_eq!(victim_ids, vec!["l-a", "l-b"]);

        // One unrevocable sibling protects the whole gang
        let res2 = sched
            .schedule(
                vec![urgent],
                cells,
                vec![
                    make_member("l-a", "cell-a", true),
                    make_member("l-b", "cell-b", false),
                ],
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
        assert!(res2.preemptions.is_empty());
    }
}
