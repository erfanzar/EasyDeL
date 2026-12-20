// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Pure Rust domain models mirroring `eyvan.domain.models`.

use std::cmp::Ordering;

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::decimal::Dec;

/// Strict workload priority bands, ordered from lowest to highest.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(i32)]
pub enum PriorityBand {
    Batch = 0,
    Interactive = 1,
    Production = 2,
}

impl PriorityBand {
    pub fn from_i32(v: i32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Batch),
            1 => Ok(Self::Interactive),
            2 => Ok(Self::Production),
            other => Err(format!("unknown priority band {other}")),
        }
    }
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

macro_rules! str_enum {
    ($(#[$m:meta])* pub enum $name:ident ($lbl:literal) { $($(#[$vm:meta])* $v:ident => $s:literal),+ $(,)? }) => {
        $(#[$m])*
        #[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
        pub enum $name { $($(#[$vm])* $v,)+ }
        impl $name {
            pub const fn as_str(self) -> &'static str { match self { $(Self::$v => $s,)+ } }
            pub fn parse(s: &str) -> Result<Self, String> {
                match s { $($s => Ok(Self::$v),)+ other => Err(format!("unknown {} {other:?}", $lbl)) }
            }
        }
    };
}

/// Commercial and interruption semantics of a capacity pool.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CapacityClass {
    Reserved,
    OnDemand,
    Spot,
    FlexStart,
}

impl CapacityClass {
    pub fn parse(s: &str) -> Result<Self, String> {
        let norm = |k: &str| match k {
            "reserved" => Some(Self::Reserved),
            "on_demand" | "ondemand" => Some(Self::OnDemand),
            "spot" => Some(Self::Spot),
            "flex_start" => Some(Self::FlexStart),
            _ => None,
        };
        norm(s)
            .or_else(|| norm(&s.trim().to_ascii_lowercase().replace(['-', ' '], "_")))
            .ok_or_else(|| format!("unknown capacity class {s:?}"))
    }
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reserved => "reserved",
            Self::OnDemand => "on_demand",
            Self::Spot => "spot",
            Self::FlexStart => "flex_start",
        }
    }
    pub const fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

str_enum!(pub enum WorkerResourceScope ("worker resource scope") {
    PerWorker => "per_worker",
    AtomicCell => "atomic_cell",
});

str_enum!(pub enum PlacementMode ("placement mode") {
    Atomic => "atomic",
    Elastic => "elastic",
});

str_enum!(#[derive(Default)] pub enum CheckpointMode ("checkpoint mode") {
    #[default]
    None => "none",
    OnPreemption => "on_preemption",
    Periodic => "periodic",
});

str_enum!(pub enum PreemptionActionKind ("preemption action") {
    CheckpointAndStop => "checkpoint_and_stop",
    Terminate => "terminate",
});

str_enum!(pub enum InfeasibilityCode ("infeasibility code") {
    NoCells => "no_cells",
    HardConstraint => "hard_constraint",
    TopologyMismatch => "topology_mismatch",
    CapacityClassMismatch => "capacity_class_mismatch",
    RuntimeUnsupported => "runtime_unsupported",
    ReplicaCountUnsupported => "replica_count_unsupported",
    ReplicaTooLarge => "replica_too_large",
    InsufficientCapacity => "insufficient_capacity",
    QuotaExceeded => "quota_exceeded",
    BudgetExceeded => "budget_exceeded",
    UnpricedCell => "unpriced_cell",
    PreemptionUnsafe => "preemption_unsafe",
});

/// Format a string matching Python's `repr(s)` for single-line ASCII/UTF-8 identifiers.
pub fn py_str_repr(s: &str) -> String {
    let dbl = s.contains('\'') && !s.contains('"');
    let q = if dbl { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(q);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' if !dbl => out.push_str("\\'"),
            '"' if dbl => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

pub fn py_opt_str_repr(opt: &Option<String>) -> String {
    opt.as_deref()
        .map_or_else(|| "None".to_string(), py_str_repr)
}

#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct IdentityScope {
    pub tenant_id: String,
    pub project_id: Option<String>,
    pub principal_id: Option<String>,
}

impl IdentityScope {
    pub fn tenant(t: impl Into<String>) -> Self {
        Self {
            tenant_id: t.into(),
            project_id: None,
            principal_id: None,
        }
    }
    pub fn project(t: impl Into<String>, p: impl Into<String>) -> Self {
        Self {
            tenant_id: t.into(),
            project_id: Some(p.into()),
            principal_id: None,
        }
    }
    pub fn principal(t: impl Into<String>, p: impl Into<String>, u: impl Into<String>) -> Self {
        Self {
            tenant_id: t.into(),
            project_id: Some(p.into()),
            principal_id: Some(u.into()),
        }
    }
    pub fn py_repr(&self) -> String {
        format!(
            "IdentityScope(tenant_id={}, project_id={}, principal_id={})",
            py_str_repr(&self.tenant_id),
            py_opt_str_repr(&self.project_id),
            py_opt_str_repr(&self.principal_id),
        )
    }
    pub fn tuple_repr(&self) -> String {
        format!(
            "({}, {}, {})",
            py_str_repr(&self.tenant_id),
            py_opt_str_repr(&self.project_id),
            py_opt_str_repr(&self.principal_id),
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct WorkloadIdentity {
    pub tenant_id: String,
    pub project_id: String,
    pub principal_id: String,
}

impl WorkloadIdentity {
    pub fn new(t: impl Into<String>, p: impl Into<String>, u: impl Into<String>) -> Self {
        Self {
            tenant_id: t.into(),
            project_id: p.into(),
            principal_id: u.into(),
        }
    }
    pub fn scopes(&self) -> [IdentityScope; 3] {
        [
            IdentityScope::tenant(self.tenant_id.clone()),
            IdentityScope::project(self.tenant_id.clone(), self.project_id.clone()),
            IdentityScope::principal(
                self.tenant_id.clone(),
                self.project_id.clone(),
                self.principal_id.clone(),
            ),
        ]
    }
}

/// Canonical named resource vector (materialized output form).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResourceVector {
    pub items: Vec<(String, Dec)>,
}

/// Interner assigning `u32` IDs to resource names in lexicographic order.
#[derive(Clone, Debug, Default)]
pub struct ResourceInterner {
    names: Vec<String>,
    by_name: FxHashMap<String, u32>,
    tpu_id: Option<u32>,
}

impl ResourceInterner {
    #[inline]
    pub fn intern_name(&mut self, name: &str) -> u32 {
        if self.names.len() <= 8 {
            if let Some(pos) = self.names.iter().position(|n| n == name) {
                return pos as u32;
            }
        } else if let Some(&id) = self.by_name.get(name) {
            return id;
        }
        let id = self.names.len() as u32;
        if name == "tpu" {
            self.tpu_id = Some(id);
        }
        let owned = name.to_owned();
        if self.names.len() == 8 {
            for (i, existing) in self.names.iter().enumerate() {
                self.by_name.insert(existing.clone(), i as u32);
            }
        }
        if self.names.len() >= 8 {
            self.by_name.insert(owned.clone(), id);
        }
        self.names.push(owned);
        id
    }

    pub fn intern_pairs(&mut self, pairs: &[(&str, Dec)]) -> FastVec {
        let mut out: SmallVec<[(u32, Dec); 2]> = SmallVec::with_capacity(pairs.len());
        for (name, qty) in pairs {
            out.push((self.intern_name(name), qty.clone()));
        }
        out.sort_unstable_by_key(|&(id, _)| id);
        FastVec { items: out }
    }

    pub fn canonicalize(&mut self) -> Option<Vec<u32>> {
        if self.names.windows(2).all(|w| w[0] < w[1]) {
            return None;
        }
        let mut order: Vec<usize> = (0..self.names.len()).collect();
        order.sort_unstable_by(|&a, &b| self.names[a].cmp(&self.names[b]));
        let mut remap = vec![0u32; self.names.len()];
        let mut new_names = Vec::with_capacity(self.names.len());
        self.by_name.clear();
        self.tpu_id = None;
        for (new_idx, &old_idx) in order.iter().enumerate() {
            remap[old_idx] = new_idx as u32;
            let name = std::mem::take(&mut self.names[old_idx]);
            if name == "tpu" {
                self.tpu_id = Some(new_idx as u32);
            }
            if order.len() > 8 {
                self.by_name.insert(name.clone(), new_idx as u32);
            }
            new_names.push(name);
        }
        self.names = new_names;
        Some(remap)
    }

    #[inline]
    pub fn tpu_id(&self) -> Option<u32> {
        self.tpu_id
    }
    #[inline]
    pub fn name(&self, id: u32) -> &str {
        &self.names[id as usize]
    }

    pub fn materialize(&self, vec: &FastVec) -> ResourceVector {
        ResourceVector {
            items: vec
                .items
                .iter()
                .map(|(id, q)| (self.name(*id).to_string(), q.clone()))
                .collect(),
        }
    }

    pub fn py_dict_repr(&self, vec: &FastVec) -> String {
        let mut out = String::from("{");
        for (i, (id, q)) in vec.items.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&py_str_repr(self.name(*id)));
            out.push_str(": Decimal('");
            out.push_str(&q.to_sci_string());
            out.push_str("')");
        }
        out.push('}');
        out
    }
}

/// Compact interned resource vector stored inline for up to 2 resources (zero heap).
#[derive(Clone, Debug, Default)]
pub struct FastVec {
    pub items: SmallVec<[(u32, Dec); 2]>,
}

impl FastVec {
    #[inline]
    pub fn empty() -> Self {
        Self {
            items: SmallVec::new(),
        }
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    #[inline]
    pub fn has_any_positive(&self) -> bool {
        self.items.iter().any(|(_, v)| v.is_positive())
    }

    pub fn remap_ids(&mut self, remap: &[u32]) {
        for (id, _) in &mut self.items {
            *id = remap[*id as usize];
        }
        self.items.sort_unstable_by_key(|&(id, _)| id);
    }

    #[inline]
    pub fn get(&self, id: u32) -> Option<&Dec> {
        self.items
            .iter()
            .take_while(|&&(k, _)| k <= id)
            .find_map(|(k, v)| (*k == id).then_some(v))
    }

    #[inline]
    fn advance_get(&self, c: &mut usize, id: u32) -> Option<&Dec> {
        while *c < self.items.len() && self.items[*c].0 < id {
            *c += 1;
        }
        self.items
            .get(*c)
            .filter(|&&(k, _)| k == id)
            .map(|(_, v)| v)
    }

    #[inline]
    fn merge_with(
        &self,
        other: &Self,
        mut on_l: impl FnMut(&Dec) -> Dec,
        mut on_r: impl FnMut(&Dec) -> Dec,
        mut on_b: impl FnMut(&Dec, &Dec) -> Dec,
    ) -> Self {
        let mut out = SmallVec::with_capacity(self.items.len().max(other.items.len()));
        let (mut i, mut j) = (0, 0);
        while i < self.items.len() && j < other.items.len() {
            let ((ka, va), (kb, vb)) = (&self.items[i], &other.items[j]);
            match ka.cmp(kb) {
                Ordering::Less => {
                    out.push((*ka, on_l(va)));
                    i += 1;
                }
                Ordering::Greater => {
                    out.push((*kb, on_r(vb)));
                    j += 1;
                }
                Ordering::Equal => {
                    out.push((*ka, on_b(va, vb)));
                    i += 1;
                    j += 1;
                }
            }
        }
        out.extend(self.items[i..].iter().map(|(k, v)| (*k, on_l(v))));
        out.extend(other.items[j..].iter().map(|(k, v)| (*k, on_r(v))));
        Self { items: out }
    }

    pub fn add(&self, o: &Self, p: usize) -> Self {
        self.merge_with(
            o,
            |a| a.add(&Dec::ZERO, p),
            |b| Dec::ZERO.add(b, p),
            |a, b| a.add(b, p),
        )
    }
    pub fn add_assign(&mut self, o: &Self, p: usize) {
        if !o.items.is_empty() {
            *self = self.add(o, p);
        }
    }
    pub fn sub(&self, o: &Self, p: usize) -> Self {
        self.merge_with(
            o,
            |a| a.sub(&Dec::ZERO, p),
            |b| Dec::ZERO.sub(b, p),
            |a, b| a.sub(b, p),
        )
    }
    pub fn sub_clamped(&self, o: &Self, p: usize) -> Self {
        let c = |d: Dec| if d.is_negative() { Dec::ZERO } else { d };
        self.merge_with(
            o,
            |a| c(a.sub(&Dec::ZERO, p)),
            |b| c(Dec::ZERO.sub(b, p)),
            |a, b| c(a.sub(b, p)),
        )
    }
    pub fn scale(&self, f: &Dec, p: usize) -> Self {
        Self {
            items: self
                .items
                .iter()
                .map(|(id, q)| (*id, q.mul(f, p)))
                .collect(),
        }
    }
    pub fn fits_within(&self, cap: &Self) -> bool {
        let mut j = 0;
        self.items
            .iter()
            .all(|(id, req)| req <= cap.advance_get(&mut j, *id).unwrap_or(&Dec::ZERO))
    }
    pub fn within_limits(&self, lims: &Self) -> bool {
        let mut i = 0;
        lims.items
            .iter()
            .all(|(id, lim)| self.advance_get(&mut i, *id).unwrap_or(&Dec::ZERO) <= lim)
    }
    pub fn dot(&self, prices: &Self, p: usize) -> Dec {
        let mut acc = Dec::ZERO;
        let mut j = 0;
        for (id, qty) in &self.items {
            acc = acc.add(
                &qty.mul(prices.advance_get(&mut j, *id).unwrap_or(&Dec::ZERO), p),
                p,
            );
        }
        acc
    }
    pub fn dominant_share(&self, denom: &Self, p: usize) -> Dec {
        if !self.has_any_positive() {
            return Dec::ZERO;
        }
        let mut best: Option<Dec> = None;
        let mut j = 0;
        for (id, qty) in &self.items {
            if qty.is_zero() {
                continue;
            }
            let cap = denom.advance_get(&mut j, *id).unwrap_or(&Dec::ZERO);
            if !cap.is_positive() {
                return Dec::PosInf;
            }
            let share = qty.div(cap, p);
            if best.as_ref().is_none_or(|prev| share > *prev) {
                best = Some(share);
            }
        }
        best.unwrap_or(Dec::ZERO)
    }
    pub fn overlay(&self, overrides: &Self) -> Self {
        self.merge_with(overrides, Dec::clone, Dec::clone, |_, vb| vb.clone())
    }
    pub fn prices_cover(&self, req: &Self) -> bool {
        let mut i = 0;
        req.items
            .iter()
            .all(|(id, q)| q.is_zero() || self.advance_get(&mut i, *id).is_some())
    }
}

pub(crate) fn lookup_pair<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    if pairs.len() <= 8 {
        pairs
            .iter()
            .find_map(|(k, v)| (k == key).then_some(v.as_str()))
    } else {
        pairs
            .binary_search_by(|(k, _)| k.as_str().cmp(key))
            .ok()
            .map(|i| pairs[i].1.as_str())
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CheckpointPolicy {
    pub mode: CheckpointMode,
    pub grace_period_seconds: i64,
    pub checkpoint_interval_seconds: Option<i64>,
    pub allow_forced_termination: bool,
}

impl CheckpointPolicy {
    #[inline]
    pub fn checkpointable(&self) -> bool {
        self.mode != CheckpointMode::None
    }
}

#[derive(Clone, Debug)]
pub struct ResourceGang {
    pub gang_id: String,
    pub replicas: i64,
    pub resources_per_replica: FastVec,
    pub required_topology: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct WorkloadSpec {
    pub workload_id: String,
    pub identity: WorkloadIdentity,
    pub gangs: Vec<ResourceGang>,
    pub priority: PriorityBand,
    pub attempt: i64,
    pub generation: i64,
    pub queue_position: i64,
    pub runtime: Option<String>,
    pub required_labels: Vec<(String, String)>,
    pub preferred_labels: Vec<(String, String)>,
    pub allowed_label_values: Vec<(String, Vec<String>)>,
    pub denied_label_values: Vec<(String, Vec<String>)>,
    pub preferred_cells: Vec<String>,
    pub allowed_capacity_classes_mask: u8,
    pub capacity_class_preference: Vec<CapacityClass>,
    pub checkpoint_policy: CheckpointPolicy,
    pub estimated_duration_seconds: i64,
    pub revocable: bool,
    pub may_preempt: bool,
    pub cell_group_count: usize,
    pub worker_count: usize,
    pub worker_resource_scope: WorkerResourceScope,
    pub placement: PlacementMode,
    pub allowed_label_combinations: Vec<Vec<(String, String)>>,
    pub tpu_chip_count: Option<i64>,
    pub tpu_chip_indexes: Option<Vec<i64>>,
    pub(crate) total_resources: FastVec,
    pub(crate) allocation_resources: FastVec,
    pub(crate) scopes: [IdentityScope; 3],
}

#[derive(Clone, Debug)]
pub struct CapacityCell {
    pub cell_id: String,
    pub capacity: FastVec,
    pub unit_prices: Option<Box<FastVec>>,
    pub max_replica_resources: Option<Box<FastVec>>,
    pub capacity_class: CapacityClass,
    pub labels: Vec<(String, String)>,
    pub topology: Vec<(String, String)>,
    pub runtimes: Option<Box<FxHashSet<String>>>,
    pub route_priority: i64,
    pub startup_latency_seconds: i64,
    pub max_gang_replicas: Option<i64>,
    pub exclusive_workloads: bool,
    pub autoscale_request_workload_id: Option<Box<str>>,
    pub enabled: bool,
    pub worker_count: usize,
    pub chip_sharing: bool,
    pub chips_per_host: Option<i64>,
    pub(crate) alive: bool,
}

impl CapacityCell {
    #[inline]
    pub fn declares_prices(&self) -> bool {
        self.unit_prices.is_some()
    }
    #[inline]
    pub fn label(&self, key: &str) -> Option<&str> {
        lookup_pair(&self.labels, key)
    }
    #[inline]
    pub fn topology_val(&self, key: &str) -> Option<&str> {
        lookup_pair(&self.topology, key)
    }
    #[inline]
    pub fn supports_runtime(&self, rt: &str) -> bool {
        self.runtimes.as_ref().is_some_and(|s| s.contains(rt))
    }
    #[inline]
    pub fn prices_cover(&self, req: &FastVec) -> bool {
        self.unit_prices
            .as_deref()
            .map_or_else(|| !req.has_any_positive(), |p| p.prices_cover(req))
    }
}

#[derive(Clone, Debug)]
pub struct ActiveLease {
    pub lease_id: String,
    pub workload_id: String,
    pub attempt: i64,
    pub cell_id: String,
    pub(crate) cell_idx: usize,
    pub resources: FastVec,
    pub resource_hours_reserved: FastVec,
    pub priority: PriorityBand,
    pub reserved_cost: Dec,
    pub checkpoint_policy: CheckpointPolicy,
    pub revocable: bool,
    pub tpu_chips: Vec<i64>,
    pub(crate) scopes: [IdentityScope; 3],
}

#[derive(Clone, Debug)]
pub struct Quota {
    pub scope: IdentityScope,
    pub limit: FastVec,
    pub weight: Dec,
}

#[derive(Clone, Debug)]
pub struct Budget {
    pub scope: IdentityScope,
    pub limit: Dec,
    pub spent: Dec,
    pub currency: String,
    pub accelerator_hour_limits: FastVec,
    pub accelerator_hours_spent: FastVec,
    pub hard_limit: bool,
}

pub struct SchedulingSnapshot {
    pub interner: ResourceInterner,
    pub workloads: Vec<WorkloadSpec>,
    pub cells: Vec<CapacityCell>,
    pub leases: Vec<ActiveLease>,
    pub quotas: Vec<Quota>,
    pub budgets: Vec<Budget>,
}

impl SchedulingSnapshot {
    pub fn canonicalize_interner(&mut self) {
        let Some(remap) = self.interner.canonicalize() else {
            return;
        };
        for w in &mut self.workloads {
            for g in &mut w.gangs {
                g.resources_per_replica.remap_ids(&remap);
            }
        }
        for c in &mut self.cells {
            c.capacity.remap_ids(&remap);
            if let Some(ref mut p) = c.unit_prices {
                p.remap_ids(&remap);
            }
            if let Some(ref mut m) = c.max_replica_resources {
                m.remap_ids(&remap);
            }
        }
        for l in &mut self.leases {
            l.resources.remap_ids(&remap);
            l.resource_hours_reserved.remap_ids(&remap);
        }
        for q in &mut self.quotas {
            q.limit.remap_ids(&remap);
        }
        for b in &mut self.budgets {
            b.accelerator_hour_limits.remap_ids(&remap);
            b.accelerator_hours_spent.remap_ids(&remap);
        }
    }
}

#[derive(Clone, Debug)]
pub struct CapacityLease {
    pub lease_id: String,
    pub workload_id: String,
    pub attempt: i64,
    pub identity: WorkloadIdentity,
    pub cell_id: String,
    pub resources: ResourceVector,
    pub priority: PriorityBand,
    pub hourly_cost: Dec,
    pub reserved_cost: Dec,
    pub resource_hours_reserved: ResourceVector,
    pub checkpoint_policy: CheckpointPolicy,
    pub revocable: bool,
    pub fencing_epoch: i64,
    pub tpu_chips: Vec<i64>,
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct PlacementScore {
    pub preferred_cell_rank: usize,
    pub preferred_label_misses: usize,
    pub route_priority: i64,
    pub capacity_class_rank: usize,
    pub startup_latency_seconds: i64,
    pub cost_unknown: bool,
    pub estimated_cost: Dec,
    pub fractional_waste: Dec,
    pub cell_id: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CellInfeasibility {
    pub cell_id: String,
    pub code: InfeasibilityCode,
    pub message: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Infeasibility {
    pub workload_id: String,
    pub code: InfeasibilityCode,
    pub message: String,
    pub cells: Vec<CellInfeasibility>,
}

#[derive(Clone, Debug)]
pub struct PlacementDecision {
    pub workload_id: String,
    pub lease: CapacityLease,
    pub score: PlacementScore,
    pub member_leases: Vec<CapacityLease>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreemptionVictim {
    pub lease_id: String,
    pub workload_id: String,
    pub action: PreemptionActionKind,
    pub grace_period_seconds: i64,
}

#[derive(Clone, Debug)]
pub struct PreemptionPlan {
    pub workload_id: String,
    pub cell_id: String,
    pub victims: Vec<PreemptionVictim>,
    pub replacement_lease: CapacityLease,
    pub score: PlacementScore,
}

#[derive(Clone, Debug)]
pub struct SchedulingResult {
    pub placements: Vec<PlacementDecision>,
    pub preemptions: Vec<PreemptionPlan>,
    pub infeasibilities: Vec<Infeasibility>,
    pub considered_order: Vec<String>,
}
