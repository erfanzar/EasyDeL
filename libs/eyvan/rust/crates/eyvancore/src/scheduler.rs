// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Deterministic, side-effect-free Eyvan scheduling policy core.

use std::cell::OnceCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::hash::Hash;
use std::ops::Deref;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::decimal::Dec;
use crate::models::{
    py_str_repr, ActiveLease, Budget, CapacityCell, CapacityLease, CellInfeasibility, FastVec,
    IdentityScope, Infeasibility, InfeasibilityCode, PlacementDecision, PlacementMode,
    PlacementScore, PreemptionActionKind, PreemptionPlan, PreemptionVictim, PriorityBand, Quota,
    ResourceInterner, SchedulingResult, SchedulingSnapshot, WorkerResourceScope, WorkloadSpec,
};
use crate::sha256::make_lease_id;
use crate::tpu_chips::pick_chips;

const UNPRICED_MSG: &str = "cell declares no unit prices at all, so its cost is unknown; a hard budget cannot be enforced against unknown prices";
const ELASTIC_UNPRICED_MSG: &str = "cell declares no unit prices at all, so its cost is unknown";
const ALL_UNPRICED_MSG: &str = "every feasible cell lacks declared prices entirely, so costs are unknown; hard budgets cannot be enforced against unknown prices";

enum MaybeOwnedVec<'a> {
    Borrowed(&'a FastVec),
    Owned(FastVec),
}
impl Deref for MaybeOwnedVec<'_> {
    type Target = FastVec;
    #[inline]
    fn deref(&self) -> &FastVec {
        match self {
            Self::Borrowed(v) => v,
            Self::Owned(v) => v,
        }
    }
}

struct LeaseAccounting {
    leases: Vec<ActiveLease>,
    leases_by_cell: FxHashMap<usize, Vec<usize>>,
    leases_by_workload: FxHashMap<String, Vec<usize>>,
    usage_by_cell: FxHashMap<usize, FastVec>,
    usage_by_scope: FxHashMap<IdentityScope, FastVec>,
    reserved_cost_by_scope: FxHashMap<IdentityScope, Dec>,
    resource_hours_by_scope: FxHashMap<IdentityScope, FastVec>,
    track_budgets: bool,
    prec: usize,
}

impl LeaseAccounting {
    fn new(track_budgets: bool, prec: usize) -> Self {
        Self {
            leases: Vec::new(),
            leases_by_cell: FxHashMap::default(),
            leases_by_workload: FxHashMap::default(),
            usage_by_cell: FxHashMap::default(),
            usage_by_scope: FxHashMap::default(),
            reserved_cost_by_scope: FxHashMap::default(),
            resource_hours_by_scope: FxHashMap::default(),
            track_budgets,
            prec,
        }
    }

    fn add(&mut self, lease: ActiveLease) {
        let idx = self.leases.len();
        self.leases_by_cell
            .entry(lease.cell_idx)
            .or_default()
            .push(idx);
        self.leases_by_workload
            .entry(lease.workload_id.clone())
            .or_default()
            .push(idx);
        self.usage_by_cell
            .entry(lease.cell_idx)
            .or_default()
            .add_assign(&lease.resources, self.prec);
        for scope in &lease.scopes {
            self.usage_by_scope
                .entry(scope.clone())
                .or_default()
                .add_assign(&lease.resources, self.prec);
            if self.track_budgets {
                let e = self
                    .reserved_cost_by_scope
                    .entry(scope.clone())
                    .or_insert(Dec::ZERO);
                *e = e.add(&lease.reserved_cost, self.prec);
                self.resource_hours_by_scope
                    .entry(scope.clone())
                    .or_default()
                    .add_assign(&lease.resource_hours_reserved, self.prec);
            }
        }
        self.leases.push(lease);
    }

    #[inline]
    fn remaining_fast<'a>(&self, ci: usize, cap: &'a FastVec) -> MaybeOwnedVec<'a> {
        if !self.cell_has_leases(ci) {
            MaybeOwnedVec::Borrowed(cap)
        } else {
            MaybeOwnedVec::Owned(self.remaining(ci, cap))
        }
    }

    fn remaining(&self, ci: usize, cap: &FastVec) -> FastVec {
        match self.usage_by_cell.get(&ci) {
            Some(used) => cap.sub_clamped(used, self.prec),
            None => cap.sub_clamped(&FastVec::empty(), self.prec),
        }
    }

    #[inline]
    fn cell_has_leases(&self, ci: usize) -> bool {
        !self.leases.is_empty() && self.leases_by_cell.contains_key(&ci)
    }
    #[inline]
    fn leases_for_cell(&self, ci: usize) -> &[usize] {
        if self.leases.is_empty() {
            &[]
        } else {
            self.leases_by_cell.get(&ci).map_or(&[], Vec::as_slice)
        }
    }
    #[inline]
    fn leases_for_workload(&self, wid: &str) -> &[usize] {
        self.leases_by_workload.get(wid).map_or(&[], Vec::as_slice)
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
    fn cmp(&self, o: &Self) -> Ordering {
        self.share
            .cmp(&o.share)
            .then_with(|| self.tenant_id.cmp(&o.tenant_id))
            .then_with(|| self.project_id.cmp(&o.project_id))
            .then_with(|| self.principal_id.cmp(&o.principal_id))
            .then_with(|| self.version.cmp(&o.version))
    }
}
impl PartialOrd for ScopeHeapEntry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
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
    fn cmp(&self, o: &Self) -> Ordering {
        self.queue_position
            .cmp(&o.queue_position)
            .then_with(|| self.workload_id.cmp(&o.workload_id))
            .then_with(|| self.attempt.cmp(&o.attempt))
    }
}
impl PartialOrd for WorkloadHeapEntry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

struct HierarchicalDrfQueue {
    workloads: FxHashMap<IdentityScope, BinaryHeap<Reverse<WorkloadHeapEntry>>>,
    parent: FxHashMap<IdentityScope, Option<IdentityScope>>,
    active_children: FxHashMap<Option<IdentityScope>, FxHashSet<IdentityScope>>,
    heaps: FxHashMap<Option<IdentityScope>, BinaryHeap<Reverse<ScopeHeapEntry>>>,
    versions: FxHashMap<IdentityScope, u64>,
    next_version: u64,
}

impl HierarchicalDrfQueue {
    fn new(band: &[usize], all: &[WorkloadSpec], share: &impl Fn(&IdentityScope) -> Dec) -> Self {
        let mut q = Self {
            workloads: FxHashMap::default(),
            parent: FxHashMap::default(),
            active_children: FxHashMap::default(),
            heaps: FxHashMap::default(),
            versions: FxHashMap::default(),
            next_version: 0,
        };
        for &wi in band {
            let w = &all[wi];
            let [t, p, u] = &w.scopes;
            for (child, par) in [(t, None), (p, Some(t.clone())), (u, Some(p.clone()))] {
                q.parent.insert(child.clone(), par.clone());
                q.active_children
                    .entry(par)
                    .or_default()
                    .insert(child.clone());
            }
            q.workloads
                .entry(u.clone())
                .or_default()
                .push(Reverse(WorkloadHeapEntry {
                    queue_position: w.queue_position,
                    workload_id: w.workload_id.clone(),
                    attempt: w.attempt,
                    workload_idx: wi,
                }));
        }
        for s in q.parent.keys().cloned().collect::<Vec<_>>() {
            q.push_scope(&s, share);
        }
        q
    }

    fn is_empty(&self) -> bool {
        self.active_children
            .get(&None)
            .is_none_or(FxHashSet::is_empty)
    }

    fn pop(&mut self) -> usize {
        let t = self.peek_child(None);
        let p = self.peek_child(Some(&t));
        let u = self.peek_child(Some(&p));
        let entry = self
            .workloads
            .get_mut(&u)
            .expect("active")
            .pop()
            .expect("non-empty")
            .0;
        if self.workloads.get(&u).is_none_or(BinaryHeap::is_empty) {
            self.deactivate(&u);
        }
        entry.workload_idx
    }

    fn refresh_scopes(
        &mut self,
        scopes: &[IdentityScope; 3],
        share: &impl Fn(&IdentityScope) -> Dec,
    ) {
        for s in scopes {
            if self.versions.contains_key(s) {
                self.push_scope(s, share);
            }
        }
    }

    fn push_scope(&mut self, scope: &IdentityScope, share: &impl Fn(&IdentityScope) -> Dec) {
        self.next_version += 1;
        let version = self.next_version;
        self.versions.insert(scope.clone(), version);
        let par = self.parent.get(scope).cloned().unwrap_or(None);
        self.heaps
            .entry(par)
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
        let heap = self.heaps.get_mut(&parent.cloned()).expect("parent heap");
        loop {
            let top = &heap.peek().expect("non-empty heap").0;
            if self.versions.get(&top.scope) == Some(&top.version) {
                return top.scope.clone();
            }
            heap.pop();
        }
    }

    fn deactivate(&mut self, scope: &IdentityScope) {
        self.versions.remove(scope);
        let par = self.parent.get(scope).cloned().unwrap_or(None);
        if let Some(sibs) = self.active_children.get_mut(&par) {
            sibs.remove(scope);
            if sibs.is_empty() {
                if let Some(p) = par {
                    self.deactivate(&p);
                }
            }
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
struct ScorePrefix {
    preferred_cell_rank: usize,
    preferred_label_misses: usize,
    route_priority: i64,
    capacity_class_rank: usize,
    startup_latency_seconds: i64,
    cost_unknown: bool,
}

impl ScorePrefix {
    fn into_score(
        self,
        estimated_cost: Dec,
        fractional_waste: Dec,
        cell_id: String,
    ) -> PlacementScore {
        PlacementScore {
            preferred_cell_rank: self.preferred_cell_rank,
            preferred_label_misses: self.preferred_label_misses,
            route_priority: self.route_priority,
            capacity_class_rank: self.capacity_class_rank,
            startup_latency_seconds: self.startup_latency_seconds,
            cost_unknown: self.cost_unknown,
            estimated_cost,
            fractional_waste,
            cell_id,
        }
    }
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct FastScore {
    prefix: ScorePrefix,
    estimated_cost: Dec,
    fractional_waste: Dec,
    cell_idx: usize,
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct PreemptionSortKey {
    prefix: ScorePrefix,
    estimated_cost: Dec,
    victim_priority_sum: i64,
    victim_count: usize,
    fractional_waste: Dec,
    victim_lease_ids: Vec<String>,
    cell_id: String,
}

struct PreemptionCandidate {
    plan: PreemptionPlan,
    replacement: ActiveLease,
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
        leases: Vec<ActiveLease>,
    },
    Preempted {
        plan: Box<PreemptionPlan>,
        replacement: Box<ActiveLease>,
        cell_idx: usize,
    },
    Infeasible(Infeasibility),
}

struct CandidatePack {
    cell_idx: usize,
    hourly_cost: Dec,
    reserved_cost: Dec,
    resource_hours: FastVec,
    score: FastScore,
}
impl Eq for CandidatePack {}
impl PartialEq for CandidatePack {
    fn eq(&self, o: &Self) -> bool {
        self.score == o.score
    }
}
impl Ord for CandidatePack {
    fn cmp(&self, o: &Self) -> Ordering {
        self.score.cmp(&o.score)
    }
}
impl PartialOrd for CandidatePack {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

struct CostSpec<'a> {
    req: &'a FastVec,
    res_h: &'a FastVec,
    dur_h: &'a Dec,
    uh: &'a Dec,
    ur: &'a Dec,
    has_hard: bool,
    req_wc_eq: bool,
}

struct Pass<'a> {
    prec: usize,
    cells: &'a [CapacityCell],
    alive_cells: usize,
    acct: &'a LeaseAccounting,
    quotas: &'a FxHashMap<IdentityScope, Quota>,
    budgets: &'a FxHashMap<IdentityScope, Budget>,
    interner: &'a ResourceInterner,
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

    pub fn schedule(&self, mut snap: SchedulingSnapshot) -> Result<SchedulingResult, String> {
        if !snap.cells.windows(2).all(|w| w[0].cell_id < w[1].cell_id) {
            check_unique(snap.cells.iter().map(|c| c.cell_id.as_str()), |id| {
                format!("duplicate cell_id {}", py_str_repr(id))
            })?;
            snap.cells
                .sort_unstable_by(|a, b| a.cell_id.cmp(&b.cell_id));
        }
        check_unique(snap.quotas.iter().map(|q| &q.scope), |s| {
            format!("duplicate quota scope {}", s.tuple_repr())
        })?;
        check_unique(snap.budgets.iter().map(|b| &b.scope), |s| {
            format!("duplicate budget scope {}", s.tuple_repr())
        })?;
        check_unique(
            snap.workloads.iter().map(|w| w.workload_id.as_str()),
            |id| format!("duplicate workload_id {}", py_str_repr(id)),
        )?;
        check_unique(snap.leases.iter().map(|l| l.lease_id.as_str()), |id| {
            format!("duplicate lease_id {}", py_str_repr(id))
        })?;

        if !snap.workloads.is_empty() && !snap.leases.is_empty() {
            let active: FxHashSet<_> = snap
                .leases
                .iter()
                .map(|l| (l.workload_id.as_str(), l.attempt))
                .collect();
            if let Some((wid, att)) = snap
                .workloads
                .iter()
                .map(|w| (w.workload_id.as_str(), w.attempt))
                .filter(|k| active.contains(k))
                .min()
            {
                return Err(format!(
                    "pending workload already has an active lease: ({}, {att})",
                    py_str_repr(wid)
                ));
            }
        }

        if !snap.leases.is_empty() {
            let lookup: Option<FxHashMap<&str, usize>> = (snap.leases.len() > 256).then(|| {
                snap.cells
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (c.cell_id.as_str(), i))
                    .collect()
            });
            let mut min_unknown: Option<&str> = None;
            for lease in &mut snap.leases {
                let found = match &lookup {
                    Some(m) => m.get(lease.cell_id.as_str()).copied(),
                    None => snap
                        .cells
                        .binary_search_by(|c| c.cell_id.as_str().cmp(&lease.cell_id))
                        .ok(),
                };
                match found {
                    Some(idx) => lease.cell_idx = idx,
                    None if min_unknown.is_none_or(|u| lease.cell_id.as_str() < u) => {
                        min_unknown = Some(&lease.cell_id)
                    }
                    None => {}
                }
            }
            if let Some(cid) = min_unknown {
                return Err(format!(
                    "lease references unknown cell {}",
                    py_str_repr(cid)
                ));
            }
        }

        snap.canonicalize_interner();
        let SchedulingSnapshot {
            interner,
            mut workloads,
            mut cells,
            leases,
            quotas,
            budgets,
        } = snap;

        if !leases.is_empty() {
            let mut usage: FxHashMap<usize, FastVec> = FxHashMap::default();
            for l in &leases {
                usage
                    .entry(l.cell_idx)
                    .or_default()
                    .add_assign(&l.resources, self.prec);
            }
            if let Some(cid) = usage
                .iter()
                .filter_map(|(&ci, u)| {
                    (!u.fits_within(&cells[ci].capacity)).then_some(cells[ci].cell_id.as_str())
                })
                .min()
            {
                return Err(format!(
                    "active leases overcommit cell {}",
                    py_str_repr(cid)
                ));
            }
        }

        if let Some(cur) = budgets
            .iter()
            .filter_map(|b| (b.currency != self.currency).then_some(b.currency.as_str()))
            .min()
        {
            return Err(format!(
                "budget currency {} does not match scheduler currency {}",
                py_str_repr(cur),
                py_str_repr(&self.currency)
            ));
        }

        let quota_map: FxHashMap<_, _> = quotas.into_iter().map(|q| (q.scope.clone(), q)).collect();
        let budget_map: FxHashMap<_, _> =
            budgets.into_iter().map(|b| (b.scope.clone(), b)).collect();
        let mut acct = LeaseAccounting::new(!budget_map.is_empty(), self.prec);
        for l in leases {
            acct.add(l);
        }

        let mut by_priority: [Vec<usize>; 3] = Default::default();
        for (idx, w) in workloads.iter_mut().enumerate() {
            let mut total = FastVec::empty();
            for g in &w.gangs {
                total.add_assign(
                    &g.resources_per_replica
                        .scale(&Dec::from_i64(g.replicas), self.prec),
                    self.prec,
                );
            }
            w.allocation_resources = match w.worker_resource_scope {
                WorkerResourceScope::PerWorker => {
                    total.scale(&Dec::from_u64(w.worker_count as u64), self.prec)
                }
                WorkerResourceScope::AtomicCell => total.clone(),
            };
            w.total_resources = total;
            by_priority[w.priority.as_i32() as usize].push(idx);
        }

        let mut alive_cells = cells.len();
        let mut placements = Vec::new();
        let mut preemptions = Vec::new();
        let mut infeasibilities = Vec::new();
        let mut considered_order = Vec::with_capacity(workloads.len());
        let agg_cap: OnceCell<FastVec> = OnceCell::new();

        macro_rules! dispatch {
            ($w:expr) => {{
                considered_order.push($w.workload_id.clone());
                let pass = Pass {
                    prec: self.prec,
                    cells: &cells,
                    alive_cells,
                    acct: &acct,
                    quotas: &quota_map,
                    budgets: &budget_map,
                    interner: &interner,
                };
                match pass.schedule_one($w) {
                    OneDecision::Placed { decision, leases } => {
                        placements.push(*decision);
                        for l in leases {
                            acct.add(l);
                        }
                        true
                    }
                    OneDecision::Preempted {
                        plan,
                        replacement,
                        cell_idx,
                    } => {
                        preemptions.push(*plan);
                        acct.add(*replacement);
                        if cells[cell_idx].alive {
                            cells[cell_idx].alive = false;
                            alive_cells -= 1;
                        }
                        true
                    }
                    OneDecision::Infeasible(inf) => {
                        infeasibilities.push(inf);
                        false
                    }
                }
            }};
        }

        for prio in (0..3).rev() {
            let band = &by_priority[prio];
            if band.is_empty() {
                continue;
            }
            if band.len() == 1 {
                let _ = dispatch!(&workloads[band[0]]);
                continue;
            }
            let share = |scope: &IdentityScope, acct: &LeaseAccounting, cells: &[CapacityCell]| {
                let Some(usage) = acct.usage_by_scope.get(scope) else {
                    return Dec::ZERO;
                };
                let agg = agg_cap.get_or_init(|| {
                    let mut acc = FastVec::empty();
                    for c in cells.iter().filter(|c| c.enabled) {
                        acc.add_assign(&c.capacity, self.prec);
                    }
                    acc
                });
                match quota_map.get(scope) {
                    Some(q) => usage
                        .dominant_share(&agg.overlay(&q.limit), self.prec)
                        .div(&q.weight, self.prec),
                    None => usage.dominant_share(agg, self.prec),
                }
            };
            let mut queue =
                HierarchicalDrfQueue::new(band, &workloads, &|s| share(s, &acct, &cells));
            while !queue.is_empty() {
                let w = &workloads[queue.pop()];
                if dispatch!(w) {
                    queue.refresh_scopes(&w.scopes, &|s| share(s, &acct, &cells));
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
}

impl<'a> Pass<'a> {
    fn schedule_one(&self, w: &WorkloadSpec) -> OneDecision {
        if w.cell_group_count > 1 {
            return self.schedule_cell_group(w);
        }
        if w.placement == PlacementMode::Elastic {
            return self.schedule_elastic(w);
        }
        if self.alive_cells == 0 {
            return no_cells_infeasible(&w.workload_id);
        }

        let req = &w.allocation_resources;
        let quota_fail = self.quota_infeasibility(w, req, &[]);
        let dur_h =
            Dec::from_i64(w.estimated_duration_seconds).div(&Dec::from_i64(3600), self.prec);
        let res_h = req.scale(&dur_h, self.prec);
        let has_hard = has_hard_budget(&w.scopes, self.budgets);
        let uh = req.dot(&FastVec::empty(), self.prec);
        let ur = uh.mul(&dur_h, self.prec);

        if quota_fail.is_none() {
            let mut best: Option<(FastScore, Dec, Dec, Vec<i64>)> = None;
            for (ci, cell) in self.cells.iter().enumerate() {
                if !cell.alive
                    || self
                        .static_cell_failure::<false>(w, req, cell, true)
                        .is_some()
                    || (has_hard && !cell.declares_prices())
                {
                    continue;
                }
                let prefix = score_prefix(w, req, cell);
                if best.as_ref().is_some_and(|(bs, ..)| prefix > bs.prefix) {
                    continue;
                }
                let (hc, rc) = cell_costs(req, cell, &dur_h, &uh, &ur, self.prec);
                if best
                    .as_ref()
                    .is_some_and(|(bs, ..)| score_cannot_beat(prefix, &rc, bs))
                {
                    continue;
                }
                if !self.budgets.is_empty() && !self.budget_allows(&w.scopes, &rc, &res_h) {
                    continue;
                }
                let (busy, chips) = self.cell_occupancy::<false>(w, ci, cell);
                if busy.is_some() {
                    continue;
                }
                let rem = self.acct.remaining_fast(ci, &cell.capacity);
                if !req.fits_within(&rem) {
                    continue;
                }
                let score = FastScore {
                    prefix,
                    estimated_cost: rc.clone(),
                    fractional_waste: self.fractional_waste(req, cell, &rem),
                    cell_idx: ci,
                };
                if best.as_ref().is_none_or(|(bs, ..)| score < *bs) {
                    best = Some((score, hc, rc, chips));
                }
            }
            if let Some((score, hc, rc, chips)) = best {
                let cell = &self.cells[score.cell_idx];
                let (lease, fl) =
                    self.make_lease_pair(w, req, score.cell_idx, hc, rc, &res_h, chips);
                return OneDecision::Placed {
                    decision: Box::new(PlacementDecision {
                        workload_id: w.workload_id.clone(),
                        lease,
                        score: score.prefix.into_score(
                            score.estimated_cost,
                            score.fractional_waste,
                            cell.cell_id.clone(),
                        ),
                        member_leases: Vec::new(),
                    }),
                    leases: vec![fl],
                };
            }
        }

        let mut static_f = Vec::new();
        let mut feasible = Vec::new();
        for (ci, cell) in self.cells.iter().enumerate() {
            if !cell.alive {
                continue;
            }
            match self.static_cell_failure::<true>(w, req, cell, true) {
                Some(f) => static_f.push(f),
                None => feasible.push(ci),
            }
        }
        if feasible.is_empty() {
            return OneDecision::Infeasible(summarize_static_failures(&w.workload_id, static_f));
        }

        let mut dyn_f = Vec::new();
        let mut budget_ok = Vec::new();
        for &ci in &feasible {
            let cell = &self.cells[ci];
            let (_, rc) = cell_costs(req, cell, &dur_h, &uh, &ur, self.prec);
            if has_hard && !cell.declares_prices() {
                dyn_f.push(cell_fail(
                    &cell.cell_id,
                    InfeasibilityCode::UnpricedCell,
                    UNPRICED_MSG,
                ));
                continue;
            }
            if !self.budgets.is_empty() && !self.budget_allows(&w.scopes, &rc, &res_h) {
                dyn_f.push(cell_fail(
                    &cell.cell_id,
                    InfeasibilityCode::BudgetExceeded,
                    format!(
                        "reservation cost {} exceeds an ancestor budget",
                        rc.to_sci_string()
                    ),
                ));
                continue;
            }
            budget_ok.push(ci);
            let (busy, _) = self.cell_occupancy::<true>(w, ci, cell);
            let (code, msg) = if let Some(ref qf) = quota_fail {
                (InfeasibilityCode::QuotaExceeded, qf.message.clone())
            } else if let Some(reason) = busy {
                (InfeasibilityCode::InsufficientCapacity, reason)
            } else {
                let rem = self.acct.remaining(ci, &cell.capacity);
                (
                    InfeasibilityCode::InsufficientCapacity,
                    format!(
                        "gang requires {}, available {}",
                        self.interner.py_dict_repr(req),
                        self.interner.py_dict_repr(&rem)
                    ),
                )
            };
            dyn_f.push(cell_fail(&cell.cell_id, code, msg));
        }

        let mut best_preempt: Option<PreemptionCandidate> = None;
        let mut unsafe_preempt = false;
        if w.may_preempt && w.tpu_chip_count.is_none() {
            for &ci in &budget_ok {
                let (cand, is_unsafe) = self.preemption_candidate(w, req, ci, &dur_h, &res_h);
                unsafe_preempt |= is_unsafe;
                if let Some(c) = cand {
                    if best_preempt
                        .as_ref()
                        .is_none_or(|p| c.sort_key < p.sort_key)
                    {
                        best_preempt = Some(c);
                    }
                }
            }
        }
        if let Some(chosen) = best_preempt {
            let cell_idx = chosen.replacement.cell_idx;
            return OneDecision::Preempted {
                plan: Box::new(chosen.plan),
                replacement: Box::new(chosen.replacement),
                cell_idx,
            };
        }

        let (code, message) = if budget_ok.is_empty() {
            if !dyn_f.is_empty()
                && dyn_f
                    .iter()
                    .all(|f| f.code == InfeasibilityCode::UnpricedCell)
            {
                (
                    InfeasibilityCode::UnpricedCell,
                    ALL_UNPRICED_MSG.to_string(),
                )
            } else {
                (
                    InfeasibilityCode::BudgetExceeded,
                    "every feasible cell exceeds an ancestor budget".to_string(),
                )
            }
        } else if let Some(qf) = quota_fail {
            (InfeasibilityCode::QuotaExceeded, qf.message)
        } else if unsafe_preempt {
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
        dyn_f.sort_by(|a, b| a.cell_id.cmp(&b.cell_id));
        infeasible(&w.workload_id, code, message, dyn_f)
    }

    fn schedule_elastic(&self, w: &WorkloadSpec) -> OneDecision {
        if w.worker_resource_scope != WorkerResourceScope::PerWorker {
            return infeasible(
                &w.workload_id,
                InfeasibilityCode::HardConstraint,
                "elastic placement requires a per-worker resource scope; a gang that encodes a whole atomic cell has no per-worker shape to pack",
                Vec::new(),
            );
        }
        if self.alive_cells == 0 {
            return no_cells_infeasible(&w.workload_id);
        }

        let per_w = &w.total_resources;
        let need = w.worker_count;
        if let Some(qf) =
            self.quota_infeasibility(w, &per_w.scale(&Dec::from_u64(need as u64), self.prec), &[])
        {
            return OneDecision::Infeasible(qf);
        }

        let dur_h =
            Dec::from_i64(w.estimated_duration_seconds).div(&Dec::from_i64(3600), self.prec);
        let has_hard = has_hard_budget(&w.scopes, self.budgets);
        let prune = self.budgets.is_empty();
        let mut width_cache: FxHashMap<usize, (FastVec, FastVec, Dec, Dec)> = FxHashMap::default();
        let mut cands = Vec::new();
        let mut by_width: FxHashMap<usize, BinaryHeap<CandidatePack>> = FxHashMap::default();

        for (ci, cell) in self.cells.iter().enumerate() {
            if !cell.alive || cell.worker_count > need {
                continue;
            }
            let wc = cell.worker_count;
            let (pc, rh, uh, ur) = width_cache.entry(wc).or_insert_with(|| {
                let pc = per_w.scale(&Dec::from_u64(wc as u64), self.prec);
                let rh = pc.scale(&dur_h, self.prec);
                let uh = pc.dot(&FastVec::empty(), self.prec);
                let ur = uh.mul(&dur_h, self.prec);
                (pc, rh, uh, ur)
            });
            let spec = CostSpec {
                req: pc,
                res_h: rh,
                dur_h: &dur_h,
                uh,
                ur,
                has_hard,
                req_wc_eq: false,
            };
            let heap = prune.then(|| (by_width.entry(wc).or_default(), need / wc));
            if let Some(c) =
                self.eval_pack_cell(w, ci, &spec, heap.as_ref().map(|(h, cap)| (&**h, *cap)))
            {
                match heap {
                    Some((h, cap)) => push_top_k(h, cap, c),
                    None => cands.push(c),
                }
            }
        }
        if prune {
            cands.extend(by_width.into_values().flatten());
        }
        cands.sort_by(|a, b| {
            self.cells[b.cell_idx]
                .worker_count
                .cmp(&self.cells[a.cell_idx].worker_count)
                .then_with(|| a.score.cmp(&b.score))
        });

        let mut packs: Vec<Option<Vec<usize>>> = vec![None; need + 1];
        packs[0] = Some(Vec::new());
        let mut last_w = 0usize;
        let mut seen_w = 0usize;
        for (i, c) in cands.iter().enumerate() {
            let width = self.cells[c.cell_idx].worker_count;
            seen_w = if width == last_w {
                seen_w + 1
            } else {
                last_w = width;
                1
            };
            if seen_w > need / width {
                continue;
            }
            for total in (0..=(need - width)).rev() {
                if let Some(ref m) = packs[total] {
                    let comb = total + width;
                    if packs[comb].as_ref().is_none_or(|p| m.len() + 1 < p.len()) {
                        let mut next = Vec::with_capacity(m.len() + 1);
                        next.extend_from_slice(m);
                        next.push(i);
                        packs[comb] = Some(next);
                    }
                }
            }
        }

        let packed = (0..=need).rev().find(|&t| packs[t].is_some()).unwrap_or(0);
        if packed < need {
            for c in self.cells.iter().filter(|c| c.alive) {
                width_cache.entry(c.worker_count).or_insert_with(|| {
                    (
                        per_w.scale(&Dec::from_u64(c.worker_count as u64), self.prec),
                        FastVec::empty(),
                        Dec::ZERO,
                        Dec::ZERO,
                    )
                });
            }
            let (mut all, dyn_f) = self.collect_pack_failures(
                w,
                has_hard,
                false,
                Some(need),
                "packed workers require",
                ELASTIC_UNPRICED_MSG,
                |c| &width_cache[&c.worker_count].0,
            );
            if cands.is_empty() && !all.is_empty() {
                return OneDecision::Infeasible(summarize_static_failures(&w.workload_id, all));
            }
            all.extend(dyn_f);
            all.sort_by(|a, b| a.cell_id.cmp(&b.cell_id));
            return infeasible(
                &w.workload_id,
                InfeasibilityCode::InsufficientCapacity,
                format!(
                    "elastic placement requires {need} workers; warm cells cover {packed} and no cell fits the remaining {}",
                    need - packed
                ),
                all,
            );
        }

        let mut selected = packs[need].take().expect("packed == need");
        let (mut total_cost, total_hours) = sum_pack_totals(&cands, &selected, self.prec);

        if !self.budgets.is_empty() && !self.budget_allows(&w.scopes, &total_cost, &total_hours) {
            let mut aff: FxHashMap<(usize, usize), (Dec, Vec<usize>)> = FxHashMap::default();
            aff.insert((0, 0), (Dec::ZERO, Vec::new()));
            let mut cheapest: FxHashMap<usize, BinaryHeap<Dec>> = FxHashMap::default();
            for (i, c) in cands.iter().enumerate() {
                let width = self.cells[c.cell_idx].worker_count;
                let h = cheapest.entry(width).or_default();
                if h.len() >= need / width {
                    if h.peek().is_some_and(|worst| c.reserved_cost >= *worst) {
                        continue;
                    }
                    h.pop();
                }
                h.push(c.reserved_cost.clone());
                for ((tot, cnt), (cost, m)) in
                    aff.iter().map(|(&k, v)| (k, v.clone())).collect::<Vec<_>>()
                {
                    let comb = tot + width;
                    if comb <= need {
                        let key = (comb, cnt + 1);
                        let price = cost.add(&c.reserved_cost, self.prec);
                        if aff.get(&key).is_none_or(|(p, _)| price < *p) {
                            let mut next = Vec::with_capacity(m.len() + 1);
                            next.extend_from_slice(&m);
                            next.push(i);
                            aff.insert(key, (price, next));
                        }
                    }
                }
            }
            let mut alts: Vec<_> = aff
                .into_iter()
                .filter_map(|((t, c), (cost, m))| (t == need).then_some((c, cost, m)))
                .collect();
            alts.sort();
            match alts
                .into_iter()
                .find(|(_, cost, _)| self.budget_allows(&w.scopes, cost, &total_hours))
            {
                Some((_, cost, members)) => {
                    selected = members;
                    total_cost = cost;
                }
                None => {
                    return infeasible(
                        &w.workload_id,
                        InfeasibilityCode::BudgetExceeded,
                        format!(
                            "elastic reservation cost {} exceeds an ancestor budget",
                            total_cost.to_sci_string()
                        ),
                        Vec::new(),
                    );
                }
            }
        }

        self.finalize_multi_cell(w, &cands, &selected, total_cost, |c| {
            &width_cache[&c.worker_count].0
        })
    }

    fn schedule_cell_group(&self, w: &WorkloadSpec) -> OneDecision {
        if self.alive_cells == 0 {
            return no_cells_infeasible(&w.workload_id);
        }
        let n = w.cell_group_count;
        let req = &w.allocation_resources;
        if let Some(qf) =
            self.quota_infeasibility(w, &req.scale(&Dec::from_u64(n as u64), self.prec), &[])
        {
            return OneDecision::Infeasible(qf);
        }

        let dur_h =
            Dec::from_i64(w.estimated_duration_seconds).div(&Dec::from_i64(3600), self.prec);
        let res_h = req.scale(&dur_h, self.prec);
        let has_hard = has_hard_budget(&w.scopes, self.budgets);
        let uh = req.dot(&FastVec::empty(), self.prec);
        let ur = uh.mul(&dur_h, self.prec);
        let spec = CostSpec {
            req,
            res_h: &res_h,
            dur_h: &dur_h,
            uh: &uh,
            ur: &ur,
            has_hard,
            req_wc_eq: true,
        };
        let prune = self.budgets.is_empty();
        let mut cands = Vec::new();
        let mut heap = BinaryHeap::new();

        for ci in 0..self.cells.len() {
            if !self.cells[ci].alive {
                continue;
            }
            if let Some(c) = self.eval_pack_cell(w, ci, &spec, prune.then_some((&heap, n))) {
                if prune {
                    push_top_k(&mut heap, n, c);
                } else {
                    cands.push(c);
                }
            }
        }
        if prune {
            cands = heap.into_vec();
        }

        if cands.len() < n {
            let (mut all, mut dyn_f) = self.collect_pack_failures(
                w,
                has_hard,
                true,
                None,
                "pod requires",
                UNPRICED_MSG,
                |_| req,
            );
            if cands.is_empty() && !all.is_empty() {
                return OneDecision::Infeasible(summarize_static_failures(&w.workload_id, all));
            }
            if cands.is_empty()
                && !dyn_f.is_empty()
                && dyn_f
                    .iter()
                    .all(|f| f.code == InfeasibilityCode::UnpricedCell)
            {
                dyn_f.sort_by(|a, b| a.cell_id.cmp(&b.cell_id));
                return infeasible(
                    &w.workload_id,
                    InfeasibilityCode::UnpricedCell,
                    ALL_UNPRICED_MSG,
                    dyn_f,
                );
            }
            all.extend(dyn_f);
            all.sort_by(|a, b| a.cell_id.cmp(&b.cell_id));
            return infeasible(
                &w.workload_id,
                InfeasibilityCode::InsufficientCapacity,
                format!(
                    "pod group requires {n} distinct cells, but only {} are currently free",
                    cands.len()
                ),
                all,
            );
        }

        cands.sort_by(|a, b| a.score.cmp(&b.score));
        let mut selected: Vec<usize> = (0..n).collect();
        let (mut total_cost, total_hours) = sum_pack_totals(&cands, &selected, self.prec);

        if !self.budgets.is_empty() && !self.budget_allows(&w.scopes, &total_cost, &total_hours) {
            let mut picked: Vec<usize> = Vec::with_capacity(n);
            for i in 0..cands.len() {
                let rem_n = n - picked.len() - 1;
                if cands.len() - (i + 1) < rem_n {
                    break;
                }
                let mut rest: Vec<&Dec> = cands[i + 1..].iter().map(|c| &c.reserved_cost).collect();
                if rem_n > 0 && rem_n < rest.len() {
                    rest.select_nth_unstable(rem_n);
                }
                rest.truncate(rem_n);
                rest.sort_unstable();
                let mut cost = picked
                    .iter()
                    .fold(Dec::ZERO, |a, &s| a.add(&cands[s].reserved_cost, self.prec))
                    .add(&cands[i].reserved_cost, self.prec);
                for c in rest {
                    cost = cost.add(c, self.prec);
                }
                if self.budget_allows(&w.scopes, &cost, &total_hours) {
                    picked.push(i);
                    if picked.len() == n {
                        break;
                    }
                }
            }
            if picked.len() != n {
                return infeasible(
                    &w.workload_id,
                    InfeasibilityCode::BudgetExceeded,
                    format!(
                        "pod group reservation cost {} exceeds an ancestor budget",
                        total_cost.to_sci_string()
                    ),
                    Vec::new(),
                );
            }
            selected = picked;
            total_cost = selected
                .iter()
                .fold(Dec::ZERO, |a, &i| a.add(&cands[i].reserved_cost, self.prec));
        }

        self.finalize_multi_cell(w, &cands, &selected, total_cost, |_| req)
    }

    fn eval_pack_cell(
        &self,
        w: &WorkloadSpec,
        ci: usize,
        s: &CostSpec<'_>,
        prune: Option<(&BinaryHeap<CandidatePack>, usize)>,
    ) -> Option<CandidatePack> {
        let cell = &self.cells[ci];
        if self
            .static_cell_failure::<false>(w, s.req, cell, s.req_wc_eq)
            .is_some()
            || (s.has_hard && !cell.declares_prices())
            || (cell.exclusive_workloads && self.acct.cell_has_leases(ci))
        {
            return None;
        }
        let rem = self.acct.remaining_fast(ci, &cell.capacity);
        if !s.req.fits_within(&rem) {
            return None;
        }
        let prefix = score_prefix(w, s.req, cell);
        let worst = prune
            .and_then(|(h, cap)| (h.len() >= cap).then(|| &h.peek().expect("non-empty").score));
        if worst.is_some_and(|bs| prefix > bs.prefix) {
            return None;
        }
        let (hc, rc) = cell_costs(s.req, cell, s.dur_h, s.uh, s.ur, self.prec);
        if worst.is_some_and(|bs| score_cannot_beat(prefix, &rc, bs)) {
            return None;
        }
        Some(CandidatePack {
            cell_idx: ci,
            hourly_cost: hc,
            reserved_cost: rc.clone(),
            resource_hours: s.res_h.clone(),
            score: FastScore {
                prefix,
                estimated_cost: rc,
                fractional_waste: self.fractional_waste(s.req, cell, &rem),
                cell_idx: ci,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_pack_failures<'b>(
        &self,
        w: &WorkloadSpec,
        has_hard: bool,
        req_wc_eq: bool,
        max_wc: Option<usize>,
        cap_prefix: &str,
        unpriced_msg: &str,
        mut req_for: impl FnMut(&'a CapacityCell) -> &'b FastVec,
    ) -> (Vec<CellInfeasibility>, Vec<CellInfeasibility>) {
        let mut static_f = Vec::new();
        let mut dyn_f = Vec::new();
        for (ci, cell) in self.cells.iter().enumerate() {
            if !cell.alive {
                continue;
            }
            let req = req_for(cell);
            if let Some(f) = self.static_cell_failure::<true>(w, req, cell, req_wc_eq) {
                static_f.push(f);
                continue;
            }
            if max_wc.is_some_and(|m| cell.worker_count > m) {
                continue;
            }
            let excl = cell.exclusive_workloads && self.acct.cell_has_leases(ci);
            let rem = self.acct.remaining_fast(ci, &cell.capacity);
            if excl || !req.fits_within(&rem) {
                let msg = if excl {
                    "cell permits exactly one active workload".to_string()
                } else {
                    let exact = self.acct.remaining(ci, &cell.capacity);
                    format!(
                        "{cap_prefix} {}, available {}",
                        self.interner.py_dict_repr(req),
                        self.interner.py_dict_repr(&exact)
                    )
                };
                dyn_f.push(cell_fail(
                    &cell.cell_id,
                    InfeasibilityCode::InsufficientCapacity,
                    msg,
                ));
            } else if has_hard && !cell.declares_prices() {
                dyn_f.push(cell_fail(
                    &cell.cell_id,
                    InfeasibilityCode::UnpricedCell,
                    unpriced_msg,
                ));
            }
        }
        (static_f, dyn_f)
    }

    fn static_cell_failure<const DETAILED: bool>(
        &self,
        w: &WorkloadSpec,
        req: &FastVec,
        cell: &CapacityCell,
        req_wc_eq: bool,
    ) -> Option<CellInfeasibility> {
        macro_rules! fail {
            ($code:expr, $msg:expr) => {
                return Some(if DETAILED {
                    cell_fail(&cell.cell_id, $code, $msg)
                } else {
                    CellInfeasibility {
                        cell_id: String::new(),
                        code: $code,
                        message: String::new(),
                    }
                })
            };
        }
        if !cell.enabled {
            fail!(InfeasibilityCode::HardConstraint, "cell is disabled");
        }
        if w.tpu_chip_count.is_some() && (!cell.chip_sharing || cell.chips_per_host.is_none()) {
            fail!(
                InfeasibilityCode::HardConstraint,
                "cell does not allow TPU chip sharing (set chip_sharing: true on its pool)"
            );
        }
        if req_wc_eq && w.worker_count != cell.worker_count {
            fail!(
                InfeasibilityCode::HardConstraint,
                format!(
                    "atomic worker count {} does not match workload worker count {}",
                    cell.worker_count, w.worker_count
                )
            );
        }
        if cell
            .autoscale_request_workload_id
            .as_deref()
            .is_some_and(|o| o != w.workload_id)
        {
            fail!(
                InfeasibilityCode::HardConstraint,
                "cell is reserved for another autoscale request"
            );
        }
        if let Some(ref rt) = w.runtime {
            if !cell.supports_runtime(rt) {
                fail!(
                    InfeasibilityCode::RuntimeUnsupported,
                    format!("runtime {} is not supported", py_str_repr(rt))
                );
            }
        }
        if (w.allowed_capacity_classes_mask & cell.capacity_class.bit()) == 0 {
            fail!(
                InfeasibilityCode::CapacityClassMismatch,
                format!(
                    "capacity class {} is not allowed",
                    py_str_repr(cell.capacity_class.as_str())
                )
            );
        }
        if w.required_labels
            .iter()
            .any(|(k, v)| cell.label(k) != Some(v.as_str()))
        {
            fail!(
                InfeasibilityCode::HardConstraint,
                format!(
                    "required labels do not match: [{}]",
                    fmt_pair_mismatches(&w.required_labels, |k| cell.label(k))
                )
            );
        }
        if !w.allowed_label_combinations.is_empty()
            && !w
                .allowed_label_combinations
                .iter()
                .any(|c| c.iter().all(|(k, v)| cell.label(k) == Some(v.as_str())))
        {
            fail!(
                InfeasibilityCode::HardConstraint,
                "cell does not match an allowed label combination"
            );
        }
        if w.allowed_label_values
            .iter()
            .any(|(k, vs)| !cell.label(k).is_some_and(|a| vs.iter().any(|v| v == a)))
            || w.denied_label_values
                .iter()
                .any(|(k, vs)| cell.label(k).is_some_and(|a| vs.iter().any(|v| v == a)))
        {
            fail!(InfeasibilityCode::HardConstraint, {
                let dis: Vec<_> = w
                    .allowed_label_values
                    .iter()
                    .filter_map(|(k, vs)| {
                        let act = cell.label(k);
                        if act.is_some_and(|a| vs.iter().any(|v| v == a)) {
                            return None;
                        }
                        let a_s = act.map_or_else(|| "None".to_string(), py_str_repr);
                        let inner = vs
                            .iter()
                            .map(|v| py_str_repr(v))
                            .collect::<Vec<_>>()
                            .join(", ");
                        let tup = if vs.len() == 1 {
                            format!("({inner},)")
                        } else {
                            format!("({inner})")
                        };
                        Some(format!("({}, {a_s}, {tup})", py_str_repr(k)))
                    })
                    .collect();
                let den: Vec<_> = w
                    .denied_label_values
                    .iter()
                    .filter_map(|(k, vs)| {
                        let a = cell.label(k)?;
                        vs.iter()
                            .any(|v| v == a)
                            .then(|| format!("({}, {})", py_str_repr(k), py_str_repr(a)))
                    })
                    .collect();
                format!(
                    "cell violates allowed or denied label policy: allowed=[{}], denied=[{}]",
                    dis.join(", "),
                    den.join(", ")
                )
            });
        }
        for g in &w.gangs {
            if let Some(max_r) = cell.max_gang_replicas {
                if g.replicas > max_r {
                    fail!(
                        InfeasibilityCode::ReplicaCountUnsupported,
                        format!(
                            "gang {} has {} replicas; cell supports at most {max_r}",
                            py_str_repr(&g.gang_id),
                            g.replicas
                        )
                    );
                }
            }
            if g.required_topology
                .iter()
                .any(|(k, v)| cell.topology_val(k) != Some(v.as_str()))
            {
                fail!(
                    InfeasibilityCode::TopologyMismatch,
                    format!(
                        "gang {} topology does not match: [{}]",
                        py_str_repr(&g.gang_id),
                        fmt_pair_mismatches(&g.required_topology, |k| cell.topology_val(k))
                    )
                );
            }
            if cell
                .max_replica_resources
                .as_deref()
                .is_some_and(|m| !g.resources_per_replica.fits_within(m))
            {
                fail!(
                    InfeasibilityCode::ReplicaTooLarge,
                    format!(
                        "gang {} has a replica larger than the cell's placement unit",
                        py_str_repr(&g.gang_id)
                    )
                );
            }
        }
        if !req.fits_within(&cell.capacity) {
            fail!(
                InfeasibilityCode::InsufficientCapacity,
                "the whole gang is larger than the cell's total capacity"
            );
        }
        None
    }

    fn quota_infeasibility(
        &self,
        w: &WorkloadSpec,
        req: &FastVec,
        victims: &[usize],
    ) -> Option<Infeasibility> {
        if self.quotas.is_empty() {
            return None;
        }
        for scope in &w.scopes {
            let Some(q) = self.quotas.get(scope) else {
                continue;
            };
            let mut rec = FastVec::empty();
            for &vi in victims {
                let v = &self.acct.leases[vi];
                if v.scopes.iter().any(|s| s == scope) {
                    rec.add_assign(&v.resources, self.prec);
                }
            }
            let after = match self.acct.usage_by_scope.get(scope) {
                Some(u) => u.sub(&rec, self.prec),
                None => FastVec::empty().sub(&rec, self.prec),
            };
            let proj = after.add(req, self.prec);
            if !proj.within_limits(&q.limit) {
                return Some(Infeasibility {
                    workload_id: w.workload_id.clone(),
                    code: InfeasibilityCode::QuotaExceeded,
                    message: format!(
                        "projected usage {} exceeds quota at {}",
                        self.interner.py_dict_repr(&proj),
                        scope.py_repr()
                    ),
                    cells: Vec::new(),
                });
            }
        }
        None
    }

    fn budget_allows(&self, scopes: &[IdentityScope; 3], rc: &Dec, res_h: &FastVec) -> bool {
        for scope in scopes {
            let Some(b) = self.budgets.get(scope).filter(|b| b.hard_limit) else {
                continue;
            };
            let ex = self
                .acct
                .reserved_cost_by_scope
                .get(scope)
                .unwrap_or(&Dec::ZERO);
            if b.spent.add(ex, self.prec).add(rc, self.prec) > b.limit {
                return false;
            }
            if !b.accelerator_hour_limits.is_empty() {
                let empty = FastVec::empty();
                let ex_h = self
                    .acct
                    .resource_hours_by_scope
                    .get(scope)
                    .unwrap_or(&empty);
                let mut proj = b.accelerator_hours_spent.add(ex_h, self.prec);
                proj.add_assign(res_h, self.prec);
                if !proj.within_limits(&b.accelerator_hour_limits) {
                    return false;
                }
            }
        }
        true
    }

    fn cell_occupancy<const DETAILED: bool>(
        &self,
        w: &WorkloadSpec,
        ci: usize,
        cell: &CapacityCell,
    ) -> (Option<String>, Vec<i64>) {
        let busy = |msg: &str| {
            (
                Some(if DETAILED {
                    msg.to_string()
                } else {
                    String::new()
                }),
                Vec::new(),
            )
        };
        let leases = self.acct.leases_for_cell(ci);
        let Some(chip_count) = w.tpu_chip_count else {
            return if cell.exclusive_workloads && !leases.is_empty() {
                busy("cell permits exactly one active workload")
            } else {
                (None, Vec::new())
            };
        };
        if leases
            .iter()
            .any(|&i| self.acct.leases[i].tpu_chips.is_empty())
        {
            return busy("cell is held whole by another workload");
        }
        let Some(cph) = cell.chips_per_host else {
            return busy("cell does not allow TPU chip sharing");
        };
        let total = self
            .interner
            .tpu_id()
            .and_then(|id| cell.capacity.get(id))
            .map_or(0, Dec::to_i64_trunc);
        let used: FxHashSet<i64> = leases
            .iter()
            .flat_map(|&i| self.acct.leases[i].tpu_chips.iter().copied())
            .collect();
        let free: FxHashSet<i64> = (0..total).filter(|c| !used.contains(c)).collect();
        if let Some(chips) =
            pick_chips(&free, chip_count, w.tpu_chip_indexes.as_deref(), total, cph)
        {
            return (None, chips);
        }
        if !DETAILED {
            return (Some(String::new()), Vec::new());
        }
        if let Some(ref idxs) = w.tpu_chip_indexes {
            let mut held: Vec<i64> = idxs.iter().copied().filter(|c| used.contains(c)).collect();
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

    fn fractional_waste(&self, req: &FastVec, cell: &CapacityCell, rem_before: &FastVec) -> Dec {
        let mut waste = Dec::ZERO;
        for (id, cap) in &cell.capacity.items {
            if cap.is_positive() {
                let rem = rem_before.get(*id).unwrap_or(&Dec::ZERO);
                let r = req.get(*id).unwrap_or(&Dec::ZERO);
                waste = waste.add(&rem.sub(r, self.prec).div(cap, self.prec), self.prec);
            }
        }
        waste
    }

    fn preemption_candidate(
        &self,
        w: &WorkloadSpec,
        req: &FastVec,
        ci: usize,
        dur_h: &Dec,
        res_h: &FastVec,
    ) -> (Option<PreemptionCandidate>, bool) {
        let cell = &self.cells[ci];
        let cell_leases = self.acct.leases_for_cell(ci);
        let excl = cell.exclusive_workloads && !cell_leases.is_empty();
        let rem = if excl {
            FastVec::empty()
        } else {
            self.acct.remaining(ci, &cell.capacity)
        };
        let deficit = compute_deficit(req, &rem, self.prec);

        let lower: Vec<usize> = cell_leases
            .iter()
            .copied()
            .filter(|&i| self.acct.leases[i].priority < w.priority && self.acct.leases[i].revocable)
            .collect();
        let mut elig: Vec<_> = lower
            .iter()
            .copied()
            .filter(|&i| victim_eligible(&self.acct.leases[i], w.priority))
            .map(|i| {
                (
                    victim_sort_key(&self.acct.leases[i], &deficit, self.prec),
                    i,
                )
            })
            .collect();
        elig.sort_by(|a, b| a.0.cmp(&b.0));

        let mut rec = FastVec::empty();
        let mut sel = Vec::new();
        let mut chosen_ids = FxHashSet::default();
        let mut sel_here = 0usize;
        for (_, li) in &elig {
            let l = &self.acct.leases[*li];
            if chosen_ids.contains(l.lease_id.as_str()) {
                continue;
            }
            let sibs: Vec<usize> = self
                .acct
                .leases_for_workload(&l.workload_id)
                .iter()
                .copied()
                .filter(|&si| self.acct.leases[si].attempt == l.attempt)
                .collect();
            if sibs
                .iter()
                .any(|&si| !victim_eligible(&self.acct.leases[si], w.priority))
            {
                continue;
            }
            for si in sibs {
                let sib = &self.acct.leases[si];
                if chosen_ids.insert(sib.lease_id.as_str()) {
                    sel.push(si);
                    if sib.cell_idx == ci {
                        rec.add_assign(&sib.resources, self.prec);
                        sel_here += 1;
                    }
                }
            }
            let avail = rem.add(&rec, self.prec);
            if (!excl || sel_here == cell_leases.len())
                && req.fits_within(&avail)
                && self.quota_infeasibility(w, req, &sel).is_none()
            {
                break;
            }
        }

        let avail = rem.add(&rec, self.prec);
        if !req.fits_within(&avail)
            || (excl && sel_here != cell_leases.len())
            || self.quota_infeasibility(w, req, &sel).is_some()
        {
            let mut all_rec = FastVec::empty();
            for &i in &lower {
                all_rec.add_assign(&self.acct.leases[i].resources, self.prec);
            }
            let is_unsafe = req.fits_within(&rem.add(&all_rec, self.prec))
                && (!excl || lower.len() == cell_leases.len())
                && self.quota_infeasibility(w, req, &lower).is_none()
                && elig.len() < lower.len();
            return (None, is_unsafe);
        }

        let mut actions = Vec::with_capacity(sel.len());
        let mut prio_sum = 0i64;
        let mut victim_ids = Vec::with_capacity(sel.len());
        for &i in &sel {
            let l = &self.acct.leases[i];
            prio_sum += l.priority.as_i32() as i64;
            victim_ids.push(l.lease_id.clone());
            actions.push(PreemptionVictim {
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

        let hc = cell.unit_prices.as_deref().map_or_else(
            || req.dot(&FastVec::empty(), self.prec),
            |p| req.dot(p, self.prec),
        );
        let rc = hc.mul(dur_h, self.prec);
        let (replacement_lease, replacement) =
            self.make_lease_pair(w, req, ci, hc, rc.clone(), res_h, Vec::new());
        let prefix = score_prefix(w, req, cell);
        let score = prefix.into_score(
            rc,
            self.fractional_waste(req, cell, &avail),
            cell.cell_id.clone(),
        );
        let sort_key = PreemptionSortKey {
            prefix,
            estimated_cost: score.estimated_cost.clone(),
            victim_priority_sum: prio_sum,
            victim_count: sel.len(),
            fractional_waste: score.fractional_waste.clone(),
            victim_lease_ids: victim_ids,
            cell_id: score.cell_id.clone(),
        };
        (
            Some(PreemptionCandidate {
                plan: PreemptionPlan {
                    workload_id: w.workload_id.clone(),
                    cell_id: cell.cell_id.clone(),
                    victims: actions,
                    replacement_lease,
                    score,
                },
                replacement,
                sort_key,
            }),
            false,
        )
    }

    fn finalize_multi_cell<'b>(
        &self,
        w: &WorkloadSpec,
        cands: &[CandidatePack],
        selected: &[usize],
        total_cost: Dec,
        resources_for: impl Fn(&'a CapacityCell) -> &'b FastVec,
    ) -> OneDecision {
        let mut leases = Vec::with_capacity(selected.len());
        let mut fls = Vec::with_capacity(selected.len());
        let mut cost_unknown = false;
        let mut waste = Dec::ZERO;
        for &i in selected {
            let c = &cands[i];
            cost_unknown |= c.score.prefix.cost_unknown;
            waste = waste.add(&c.score.fractional_waste, self.prec);
            let (l, fl) = self.make_lease_pair(
                w,
                resources_for(&self.cells[c.cell_idx]),
                c.cell_idx,
                c.hourly_cost.clone(),
                c.reserved_cost.clone(),
                &c.resource_hours,
                Vec::new(),
            );
            fls.push(fl);
            leases.push(l);
        }
        let leader = &cands[selected[0]].score;
        let mut prefix = leader.prefix;
        prefix.cost_unknown = cost_unknown;
        let leader_lease = leases.remove(0);
        OneDecision::Placed {
            decision: Box::new(PlacementDecision {
                workload_id: w.workload_id.clone(),
                lease: leader_lease,
                score: prefix.into_score(
                    total_cost,
                    waste,
                    self.cells[leader.cell_idx].cell_id.clone(),
                ),
                member_leases: leases,
            }),
            leases: fls,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_lease_pair(
        &self,
        w: &WorkloadSpec,
        req: &FastVec,
        ci: usize,
        hc: Dec,
        rc: Dec,
        res_h: &FastVec,
        tpu_chips: Vec<i64>,
    ) -> (CapacityLease, ActiveLease) {
        let cell_id = &self.cells[ci].cell_id;
        let lease_id = make_lease_id(&w.workload_id, w.attempt, w.generation, cell_id);
        let fl = ActiveLease {
            lease_id: lease_id.clone(),
            workload_id: w.workload_id.clone(),
            attempt: w.attempt,
            cell_id: String::new(),
            cell_idx: ci,
            resources: req.clone(),
            resource_hours_reserved: res_h.clone(),
            priority: w.priority,
            reserved_cost: rc.clone(),
            checkpoint_policy: w.checkpoint_policy.clone(),
            revocable: w.revocable,
            tpu_chips: tpu_chips.clone(),
            scopes: w.scopes.clone(),
        };
        let l = CapacityLease {
            lease_id,
            workload_id: w.workload_id.clone(),
            attempt: w.attempt,
            identity: w.identity.clone(),
            cell_id: cell_id.clone(),
            resources: self.interner.materialize(req),
            priority: w.priority,
            hourly_cost: hc,
            reserved_cost: rc,
            resource_hours_reserved: self.interner.materialize(res_h),
            checkpoint_policy: w.checkpoint_policy.clone(),
            revocable: w.revocable,
            fencing_epoch: 0,
            tpu_chips,
        };
        (l, fl)
    }
}

fn cell_fail(cell_id: &str, code: InfeasibilityCode, msg: impl Into<String>) -> CellInfeasibility {
    CellInfeasibility {
        cell_id: cell_id.to_string(),
        code,
        message: msg.into(),
    }
}

fn push_top_k(heap: &mut BinaryHeap<CandidatePack>, cap: usize, cand: CandidatePack) {
    if heap.len() < cap {
        heap.push(cand);
    } else if cand.score < heap.peek().expect("non-empty").score {
        heap.pop();
        heap.push(cand);
    }
}

fn check_unique<T: Eq + Hash>(
    items: impl ExactSizeIterator<Item = T>,
    err_msg: impl FnOnce(&T) -> String,
) -> Result<(), String> {
    if items.len() <= 1 {
        return Ok(());
    }
    let mut seen = FxHashSet::with_capacity_and_hasher(items.len(), Default::default());
    for item in items {
        if let Some(dup) = seen.replace(item) {
            return Err(err_msg(&dup));
        }
    }
    Ok(())
}

#[inline]
fn score_prefix(w: &WorkloadSpec, req: &FastVec, cell: &CapacityCell) -> ScorePrefix {
    ScorePrefix {
        preferred_cell_rank: if w.preferred_cells.is_empty() {
            0
        } else {
            w.preferred_cells
                .iter()
                .position(|id| id == &cell.cell_id)
                .unwrap_or(w.preferred_cells.len())
        },
        preferred_label_misses: w
            .preferred_labels
            .iter()
            .filter(|(k, v)| cell.label(k) != Some(v.as_str()))
            .count(),
        route_priority: cell.route_priority,
        capacity_class_rank: w
            .capacity_class_preference
            .iter()
            .position(|&cc| cc == cell.capacity_class)
            .unwrap_or(w.capacity_class_preference.len()),
        startup_latency_seconds: cell.startup_latency_seconds,
        cost_unknown: !cell.prices_cover(req),
    }
}

#[inline]
fn cell_costs(
    req: &FastVec,
    cell: &CapacityCell,
    dur_h: &Dec,
    uh: &Dec,
    ur: &Dec,
    prec: usize,
) -> (Dec, Dec) {
    match cell.unit_prices.as_deref() {
        Some(prices) => {
            let h = req.dot(prices, prec);
            let r = h.mul(dur_h, prec);
            (h, r)
        }
        None => (uh.clone(), ur.clone()),
    }
}

#[inline]
fn score_cannot_beat(prefix: ScorePrefix, rc: &Dec, best: &FastScore) -> bool {
    match prefix
        .cmp(&best.prefix)
        .then_with(|| rc.cmp(&best.estimated_cost))
    {
        Ordering::Greater => true,
        Ordering::Equal => best.fractional_waste.is_zero(),
        Ordering::Less => false,
    }
}

fn sum_pack_totals(cands: &[CandidatePack], selected: &[usize], prec: usize) -> (Dec, FastVec) {
    let mut cost = Dec::ZERO;
    let mut hours = FastVec::empty();
    for &i in selected {
        cost = cost.add(&cands[i].reserved_cost, prec);
        hours.add_assign(&cands[i].resource_hours, prec);
    }
    (cost, hours)
}

fn fmt_pair_mismatches<'a>(
    pairs: &[(String, String)],
    lookup: impl Fn(&str) -> Option<&'a str>,
) -> String {
    pairs
        .iter()
        .filter(|(k, v)| lookup(k) != Some(v.as_str()))
        .map(|(k, v)| format!("({}, {})", py_str_repr(k), py_str_repr(v)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn infeasible(
    wid: &str,
    code: InfeasibilityCode,
    msg: impl Into<String>,
    cells: Vec<CellInfeasibility>,
) -> OneDecision {
    OneDecision::Infeasible(Infeasibility {
        workload_id: wid.to_string(),
        code,
        message: msg.into(),
        cells,
    })
}

fn no_cells_infeasible(wid: &str) -> OneDecision {
    infeasible(
        wid,
        InfeasibilityCode::NoCells,
        "no capacity cells are registered",
        Vec::new(),
    )
}

fn has_hard_budget(
    scopes: &[IdentityScope; 3],
    budgets: &FxHashMap<IdentityScope, Budget>,
) -> bool {
    !budgets.is_empty()
        && scopes
            .iter()
            .any(|s| budgets.get(s).is_some_and(|b| b.hard_limit))
}

fn summarize_static_failures(wid: &str, failures: Vec<CellInfeasibility>) -> Infeasibility {
    let first = failures[0].code;
    Infeasibility {
        workload_id: wid.to_string(),
        code: if failures.iter().all(|f| f.code == first) {
            first
        } else {
            InfeasibilityCode::HardConstraint
        },
        message: "no cell satisfies all hard workload constraints".to_string(),
        cells: failures,
    }
}

fn victim_eligible(l: &ActiveLease, prio: PriorityBand) -> bool {
    l.priority < prio
        && l.revocable
        && (l.checkpoint_policy.checkpointable() || l.checkpoint_policy.allow_forced_termination)
}

fn compute_deficit(req: &FastVec, avail: &FastVec, prec: usize) -> FastVec {
    FastVec {
        items: req
            .items
            .iter()
            .map(|(id, q)| {
                let d = q.sub(avail.get(*id).unwrap_or(&Dec::ZERO), prec);
                (*id, if d.is_negative() { Dec::ZERO } else { d })
            })
            .collect(),
    }
}

fn victim_sort_key(l: &ActiveLease, deficit: &FastVec, prec: usize) -> VictimSortKey {
    let mut cov = Dec::ZERO;
    for (id, qty) in &deficit.items {
        if qty.is_positive() {
            let held = l.resources.get(*id).unwrap_or(&Dec::ZERO);
            cov = cov.add(&(if held < qty { held } else { qty }).div(qty, prec), prec);
        }
    }
    VictimSortKey {
        priority: l.priority.as_i32(),
        action_rank: u8::from(!l.checkpoint_policy.checkpointable()),
        neg_coverage: cov.neg(),
        grace_period_seconds: l.checkpoint_policy.grace_period_seconds,
        reserved_cost: l.reserved_cost.clone(),
        lease_id: l.lease_id.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        CapacityClass, CheckpointMode, CheckpointPolicy, ResourceGang, WorkloadIdentity,
    };

    fn fv(interner: &mut ResourceInterner, pairs: &[(&str, &str)]) -> FastVec {
        let p: Vec<_> = pairs
            .iter()
            .map(|(k, v)| (*k, Dec::parse(v).unwrap()))
            .collect();
        interner.intern_pairs(&p)
    }

    fn base_cell(
        interner: &mut ResourceInterner,
        id: &str,
        cpu: &str,
        worker_count: usize,
    ) -> CapacityCell {
        let mut rt = FxHashSet::default();
        rt.insert("eyvan-native".to_string());
        CapacityCell {
            cell_id: id.to_string(),
            capacity: fv(interner, &[("cpu", cpu)]),
            unit_prices: Some(Box::new(fv(interner, &[("cpu", "1")]))),
            max_replica_resources: None,
            capacity_class: CapacityClass::OnDemand,
            labels: Vec::new(),
            topology: Vec::new(),
            runtimes: Some(Box::new(rt)),
            route_priority: 0,
            startup_latency_seconds: 0,
            max_gang_replicas: None,
            exclusive_workloads: false,
            autoscale_request_workload_id: None,
            enabled: true,
            worker_count,
            chip_sharing: false,
            chips_per_host: None,
            alive: true,
        }
    }

    fn base_workload(
        interner: &mut ResourceInterner,
        id: &str,
        cpu: &str,
        priority: PriorityBand,
    ) -> WorkloadSpec {
        let identity = WorkloadIdentity::new("tenant", "project", "user");
        let scopes = identity.scopes();
        WorkloadSpec {
            workload_id: id.to_string(),
            identity,
            gangs: vec![ResourceGang {
                gang_id: "workers".to_string(),
                replicas: 1,
                resources_per_replica: fv(interner, &[("cpu", cpu)]),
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
            may_preempt: true,
            cell_group_count: 1,
            worker_count: 1,
            worker_resource_scope: WorkerResourceScope::AtomicCell,
            placement: PlacementMode::Atomic,
            allowed_label_combinations: Vec::new(),
            tpu_chip_count: None,
            tpu_chip_indexes: None,
            total_resources: FastVec::empty(),
            allocation_resources: FastVec::empty(),
            scopes,
        }
    }

    #[test]
    fn priority_bands_and_determinism() {
        let sched = Scheduler::new("USD", 28).unwrap();
        let mut i = ResourceInterner::default();
        let snap = SchedulingSnapshot {
            workloads: vec![
                base_workload(&mut i, "batch", "1", PriorityBand::Batch),
                base_workload(&mut i, "prod", "1", PriorityBand::Production),
                base_workload(&mut i, "interactive", "1", PriorityBand::Interactive),
            ],
            cells: vec![
                base_cell(&mut i, "z-cell", "2", 1),
                base_cell(&mut i, "a-cell", "2", 1),
            ],
            leases: Vec::new(),
            quotas: Vec::new(),
            budgets: Vec::new(),
            interner: i,
        };
        let res = sched.schedule(snap).unwrap();
        assert_eq!(res.considered_order, vec!["prod", "interactive", "batch"]);
        assert_eq!(res.placements.len(), 3);
        assert_eq!(res.placements[0].lease.cell_id, "a-cell");
    }

    #[test]
    fn elastic_dp_finds_exact_fewest_worlds_and_budget_fallback() {
        let sched = Scheduler::new("USD", 28).unwrap();
        let mut i = ResourceInterner::default();
        let mut wl = base_workload(&mut i, "pack", "8", PriorityBand::Interactive);
        wl.worker_count = 4;
        wl.worker_resource_scope = WorkerResourceScope::PerWorker;
        wl.placement = PlacementMode::Elastic;
        let cells = vec![
            base_cell(&mut i, "c0", "24", 3),
            base_cell(&mut i, "c1", "16", 2),
            base_cell(&mut i, "c2", "16", 2),
        ];
        let res = sched
            .schedule(SchedulingSnapshot {
                interner: i.clone(),
                workloads: vec![wl.clone()],
                cells,
                leases: Vec::new(),
                quotas: Vec::new(),
                budgets: Vec::new(),
            })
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

        let mut exp = base_cell(&mut i, "expensive", "32", 4);
        exp.unit_prices = Some(Box::new(fv(&mut i, &[("cpu", "10")])));
        let cheap_a = base_cell(&mut i, "cheap-a", "16", 2);
        let cheap_b = base_cell(&mut i, "cheap-b", "16", 2);
        let budget = Budget {
            scope: IdentityScope::tenant("tenant"),
            limit: Dec::parse("40").unwrap(),
            spent: Dec::ZERO,
            currency: "USD".to_string(),
            accelerator_hour_limits: FastVec::empty(),
            accelerator_hours_spent: FastVec::empty(),
            hard_limit: true,
        };
        let res2 = sched
            .schedule(SchedulingSnapshot {
                interner: i,
                workloads: vec![wl],
                cells: vec![exp, cheap_a, cheap_b],
                leases: Vec::new(),
                quotas: Vec::new(),
                budgets: vec![budget],
            })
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
        let mut i = ResourceInterner::default();
        let cpu8 = fv(&mut i, &[("cpu", "8")]);
        let scopes = WorkloadIdentity::new("tenant", "project", "user").scopes();
        let make_member = |lid: &str, cid: &str, revocable: bool| ActiveLease {
            lease_id: lid.to_string(),
            workload_id: "gang".to_string(),
            attempt: 1,
            cell_id: cid.to_string(),
            cell_idx: 0,
            resources: cpu8.clone(),
            resource_hours_reserved: FastVec::empty(),
            priority: PriorityBand::Batch,
            reserved_cost: Dec::ZERO,
            checkpoint_policy: CheckpointPolicy {
                mode: CheckpointMode::None,
                grace_period_seconds: 0,
                checkpoint_interval_seconds: None,
                allow_forced_termination: true,
            },
            revocable,
            tpu_chips: Vec::new(),
            scopes: scopes.clone(),
        };
        let urgent = base_workload(&mut i, "urgent", "8", PriorityBand::Production);
        let cells = vec![
            base_cell(&mut i, "cell-a", "8", 1),
            base_cell(&mut i, "cell-b", "8", 1),
        ];

        let res = sched
            .schedule(SchedulingSnapshot {
                interner: i.clone(),
                workloads: vec![urgent.clone()],
                cells: cells.clone(),
                leases: vec![
                    make_member("l-a", "cell-a", true),
                    make_member("l-b", "cell-b", true),
                ],
                quotas: Vec::new(),
                budgets: Vec::new(),
            })
            .unwrap();
        assert_eq!(res.preemptions.len(), 1);
        let vids: Vec<&str> = res.preemptions[0]
            .victims
            .iter()
            .map(|v| v.lease_id.as_str())
            .collect();
        assert_eq!(vids, vec!["l-a", "l-b"]);

        let res2 = sched
            .schedule(SchedulingSnapshot {
                interner: i,
                workloads: vec![urgent],
                cells,
                leases: vec![
                    make_member("l-a", "cell-a", true),
                    make_member("l-b", "cell-b", false),
                ],
                quotas: Vec::new(),
                budgets: Vec::new(),
            })
            .unwrap();
        assert!(res2.preemptions.is_empty());
    }
}
