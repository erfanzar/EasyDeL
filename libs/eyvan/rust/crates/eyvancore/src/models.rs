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
        match s {
            "reserved" => Ok(Self::Reserved),
            "on_demand" => Ok(Self::OnDemand),
            "spot" => Ok(Self::Spot),
            "flex_start" => Ok(Self::FlexStart),
            other => {
                let norm = other.trim().to_ascii_lowercase().replace(['-', ' '], "_");
                match norm.as_str() {
                    "reserved" => Ok(Self::Reserved),
                    "on_demand" | "ondemand" => Ok(Self::OnDemand),
                    "spot" => Ok(Self::Spot),
                    "flex_start" => Ok(Self::FlexStart),
                    _ => Err(format!("unknown capacity class {other:?}")),
                }
            }
        }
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
        match self {
            Self::Reserved => 1 << 0,
            Self::OnDemand => 1 << 1,
            Self::Spot => 1 << 2,
            Self::FlexStart => 1 << 3,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum WorkerResourceScope {
    PerWorker,
    AtomicCell,
}

impl WorkerResourceScope {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "per_worker" => Ok(Self::PerWorker),
            "atomic_cell" => Ok(Self::AtomicCell),
            other => Err(format!("unknown worker resource scope {other:?}")),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum PlacementMode {
    Atomic,
    Elastic,
}

impl PlacementMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "atomic" => Ok(Self::Atomic),
            "elastic" => Ok(Self::Elastic),
            other => Err(format!("unknown placement mode {other:?}")),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CheckpointMode {
    None,
    OnPreemption,
    Periodic,
}

impl CheckpointMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "none" => Ok(Self::None),
            "on_preemption" => Ok(Self::OnPreemption),
            "periodic" => Ok(Self::Periodic),
            other => Err(format!("unknown checkpoint mode {other:?}")),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::OnPreemption => "on_preemption",
            Self::Periodic => "periodic",
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum PreemptionActionKind {
    CheckpointAndStop,
    Terminate,
}

impl PreemptionActionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CheckpointAndStop => "checkpoint_and_stop",
            Self::Terminate => "terminate",
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum InfeasibilityCode {
    NoCells,
    HardConstraint,
    TopologyMismatch,
    CapacityClassMismatch,
    RuntimeUnsupported,
    ReplicaCountUnsupported,
    ReplicaTooLarge,
    InsufficientCapacity,
    QuotaExceeded,
    BudgetExceeded,
    UnpricedCell,
    PreemptionUnsafe,
}

impl InfeasibilityCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoCells => "no_cells",
            Self::HardConstraint => "hard_constraint",
            Self::TopologyMismatch => "topology_mismatch",
            Self::CapacityClassMismatch => "capacity_class_mismatch",
            Self::RuntimeUnsupported => "runtime_unsupported",
            Self::ReplicaCountUnsupported => "replica_count_unsupported",
            Self::ReplicaTooLarge => "replica_too_large",
            Self::InsufficientCapacity => "insufficient_capacity",
            Self::QuotaExceeded => "quota_exceeded",
            Self::BudgetExceeded => "budget_exceeded",
            Self::UnpricedCell => "unpriced_cell",
            Self::PreemptionUnsafe => "preemption_unsafe",
        }
    }
}

/// Format a string matching Python's `repr(s)` for single-line ASCII/UTF-8 identifiers.
pub fn py_str_repr(s: &str) -> String {
    let use_double = s.contains('\'') && !s.contains('"');
    let quote = if use_double { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' if !use_double => out.push_str("\\'"),
            '"' if use_double => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

pub fn py_opt_str_repr(opt: &Option<String>) -> String {
    match opt {
        Some(s) => py_str_repr(s),
        None => "None".to_string(),
    }
}

/// A tenant, project, or principal scope in the identity hierarchy.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct IdentityScope {
    pub tenant_id: String,
    pub project_id: Option<String>,
    pub principal_id: Option<String>,
}

impl IdentityScope {
    pub fn tenant(tenant_id: impl Into<String>) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            project_id: None,
            principal_id: None,
        }
    }

    pub fn project(tenant_id: impl Into<String>, project_id: impl Into<String>) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            project_id: Some(project_id.into()),
            principal_id: None,
        }
    }

    pub fn principal(
        tenant_id: impl Into<String>,
        project_id: impl Into<String>,
        principal_id: impl Into<String>,
    ) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            project_id: Some(project_id.into()),
            principal_id: Some(principal_id.into()),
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

/// Fully qualified identity charged for a workload.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct WorkloadIdentity {
    pub tenant_id: String,
    pub project_id: String,
    pub principal_id: String,
}

impl WorkloadIdentity {
    pub fn new(
        tenant_id: impl Into<String>,
        project_id: impl Into<String>,
        principal_id: impl Into<String>,
    ) -> Self {
        Self {
            tenant_id: tenant_id.into(),
            project_id: project_id.into(),
            principal_id: principal_id.into(),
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

/// Canonical named resource vector (sorted by resource name, zero entries preserved).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ResourceVector {
    pub items: Vec<(String, Dec)>,
}

impl ResourceVector {
    pub fn new(mut items: Vec<(String, Dec)>) -> Self {
        items.sort_by(|a, b| a.0.cmp(&b.0));
        Self { items }
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Interner assigning `u32` IDs to resource names in exact lexicographic order.
/// Because IDs follow lexicographic name order, iterating a sorted `FastVec`
/// preserves Python's canonical `ResourceVector._items` order identically.
#[derive(Clone, Debug, Default)]
pub struct ResourceInterner {
    names: Vec<String>,
    by_name: FxHashMap<String, u32>,
    tpu_id: Option<u32>,
}

impl ResourceInterner {
    pub fn from_names(mut names: Vec<String>) -> Self {
        names.sort_unstable();
        names.dedup();
        let mut by_name = FxHashMap::with_capacity_and_hasher(names.len(), Default::default());
        let mut tpu_id = None;
        for (idx, name) in names.iter().enumerate() {
            let id = idx as u32;
            if name == "tpu" {
                tpu_id = Some(id);
            }
            by_name.insert(name.clone(), id);
        }
        Self {
            names,
            by_name,
            tpu_id,
        }
    }

    #[inline]
    pub fn id(&self, name: &str) -> Option<u32> {
        self.by_name.get(name).copied()
    }

    #[inline]
    pub fn tpu_id(&self) -> Option<u32> {
        self.tpu_id
    }

    #[inline]
    pub fn name(&self, id: u32) -> &str {
        &self.names[id as usize]
    }

    pub fn intern_vec(&self, vec: &ResourceVector) -> FastVec {
        let mut out: SmallVec<[(u32, Dec); 4]> = SmallVec::with_capacity(vec.items.len());
        for (name, qty) in &vec.items {
            if let Some(id) = self.id(name) {
                out.push((id, qty.clone()));
            }
        }
        out.sort_unstable_by_key(|&(id, _)| id);
        FastVec { items: out }
    }

    pub fn materialize(&self, vec: &FastVec) -> ResourceVector {
        let items = vec
            .items
            .iter()
            .map(|(id, qty)| (self.name(*id).to_string(), qty.clone()))
            .collect();
        ResourceVector { items }
    }

    pub fn py_dict_repr(&self, vec: &FastVec) -> String {
        let mut out = String::from("{");
        for (i, (id, qty)) in vec.items.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(&py_str_repr(self.name(*id)));
            out.push_str(": Decimal('");
            out.push_str(&qty.to_sci_string());
            out.push_str("')");
        }
        out.push('}');
        out
    }
}

/// Compact interned resource vector stored inline for up to 4 resources (zero heap allocation).
/// Invariant: strictly sorted by `u32` resource ID, preserving zero-valued entries.
#[derive(Clone, Debug, Default)]
pub struct FastVec {
    pub items: SmallVec<[(u32, Dec); 4]>,
}

impl FastVec {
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

    #[inline]
    pub fn get(&self, id: u32) -> Option<&Dec> {
        for (k, v) in &self.items {
            if *k == id {
                return Some(v);
            }
            if *k > id {
                break;
            }
        }
        None
    }

    #[inline]
    pub fn contains_id(&self, id: u32) -> bool {
        self.get(id).is_some()
    }

    pub fn add(&self, other: &Self, prec: usize) -> Self {
        let mut out = SmallVec::with_capacity(self.items.len().max(other.items.len()));
        let (mut i, mut j) = (0, 0);
        while i < self.items.len() && j < other.items.len() {
            let (ka, va) = &self.items[i];
            let (kb, vb) = &other.items[j];
            match ka.cmp(kb) {
                Ordering::Less => {
                    out.push((*ka, va.add(&Dec::ZERO, prec)));
                    i += 1;
                }
                Ordering::Greater => {
                    out.push((*kb, Dec::ZERO.add(vb, prec)));
                    j += 1;
                }
                Ordering::Equal => {
                    out.push((*ka, va.add(vb, prec)));
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < self.items.len() {
            let (ka, va) = &self.items[i];
            out.push((*ka, va.add(&Dec::ZERO, prec)));
            i += 1;
        }
        while j < other.items.len() {
            let (kb, vb) = &other.items[j];
            out.push((*kb, Dec::ZERO.add(vb, prec)));
            j += 1;
        }
        Self { items: out }
    }

    pub fn add_assign(&mut self, other: &Self, prec: usize) {
        if other.items.is_empty() {
            return;
        }
        if self.items.is_empty() {
            *self = Self::empty().add(other, prec);
            return;
        }
        *self = self.add(other, prec);
    }

    /// Exact subtraction (`self - other`), assuming non-negative result.
    pub fn sub(&self, other: &Self, prec: usize) -> Self {
        let mut out = SmallVec::with_capacity(self.items.len().max(other.items.len()));
        let (mut i, mut j) = (0, 0);
        while i < self.items.len() && j < other.items.len() {
            let (ka, va) = &self.items[i];
            let (kb, vb) = &other.items[j];
            match ka.cmp(kb) {
                Ordering::Less => {
                    out.push((*ka, va.sub(&Dec::ZERO, prec)));
                    i += 1;
                }
                Ordering::Greater => {
                    out.push((*kb, Dec::ZERO.sub(vb, prec)));
                    j += 1;
                }
                Ordering::Equal => {
                    out.push((*ka, va.sub(vb, prec)));
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < self.items.len() {
            let (ka, va) = &self.items[i];
            out.push((*ka, va.sub(&Dec::ZERO, prec)));
            i += 1;
        }
        while j < other.items.len() {
            let (kb, vb) = &other.items[j];
            out.push((*kb, Dec::ZERO.sub(vb, prec)));
            j += 1;
        }
        Self { items: out }
    }

    /// `max(self - other, 0)` over the union of resource keys (matches `accounting.remaining`).
    pub fn sub_clamped(&self, other: &Self, prec: usize) -> Self {
        if other.items.is_empty() {
            let mut out = SmallVec::with_capacity(self.items.len());
            for (ka, va) in &self.items {
                let d = va.sub(&Dec::ZERO, prec);
                out.push((*ka, if d.is_negative() { Dec::ZERO } else { d }));
            }
            return Self { items: out };
        }
        let mut out = SmallVec::with_capacity(self.items.len().max(other.items.len()));
        let (mut i, mut j) = (0, 0);
        while i < self.items.len() && j < other.items.len() {
            let (ka, va) = &self.items[i];
            let (kb, vb) = &other.items[j];
            match ka.cmp(kb) {
                Ordering::Less => {
                    let d = va.sub(&Dec::ZERO, prec);
                    out.push((*ka, if d.is_negative() { Dec::ZERO } else { d }));
                    i += 1;
                }
                Ordering::Greater => {
                    let d = Dec::ZERO.sub(vb, prec);
                    out.push((*kb, if d.is_negative() { Dec::ZERO } else { d }));
                    j += 1;
                }
                Ordering::Equal => {
                    let d = va.sub(vb, prec);
                    out.push((*ka, if d.is_negative() { Dec::ZERO } else { d }));
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < self.items.len() {
            let (ka, va) = &self.items[i];
            let d = va.sub(&Dec::ZERO, prec);
            out.push((*ka, if d.is_negative() { Dec::ZERO } else { d }));
            i += 1;
        }
        while j < other.items.len() {
            let (kb, vb) = &other.items[j];
            let d = Dec::ZERO.sub(vb, prec);
            out.push((*kb, if d.is_negative() { Dec::ZERO } else { d }));
            j += 1;
        }
        Self { items: out }
    }

    pub fn scale(&self, factor: &Dec, prec: usize) -> Self {
        let mut out = SmallVec::with_capacity(self.items.len());
        for (id, qty) in &self.items {
            out.push((*id, qty.mul(factor, prec)));
        }
        Self { items: out }
    }

    /// Return whether every requested quantity in `self` is `<= capacity.get(id)`.
    pub fn fits_within(&self, capacity: &Self) -> bool {
        let mut j = 0;
        for (id, req) in &self.items {
            while j < capacity.items.len() && capacity.items[j].0 < *id {
                j += 1;
            }
            let cap = if j < capacity.items.len() && capacity.items[j].0 == *id {
                &capacity.items[j].1
            } else {
                &Dec::ZERO
            };
            if req > cap {
                return false;
            }
        }
        true
    }

    /// Return whether every resource constrained by `limits` satisfies `self.get(id) <= limit`.
    pub fn within_limits(&self, limits: &Self) -> bool {
        let mut i = 0;
        for (id, lim) in &limits.items {
            while i < self.items.len() && self.items[i].0 < *id {
                i += 1;
            }
            let used = if i < self.items.len() && self.items[i].0 == *id {
                &self.items[i].1
            } else {
                &Dec::ZERO
            };
            if used > lim {
                return false;
            }
        }
        true
    }

    pub fn dot(&self, prices: &Self, prec: usize) -> Dec {
        let mut acc = Dec::ZERO;
        let mut j = 0;
        for (id, qty) in &self.items {
            while j < prices.items.len() && prices.items[j].0 < *id {
                j += 1;
            }
            let price = if j < prices.items.len() && prices.items[j].0 == *id {
                &prices.items[j].1
            } else {
                &Dec::ZERO
            };
            let term = qty.mul(price, prec);
            acc = acc.add(&term, prec);
        }
        acc
    }

    pub fn dominant_share(&self, denominator: &Self, prec: usize) -> Dec {
        if !self.has_any_positive() {
            return Dec::ZERO;
        }
        let mut best: Option<Dec> = None;
        let mut j = 0;
        for (id, qty) in &self.items {
            if qty.is_zero() {
                continue;
            }
            while j < denominator.items.len() && denominator.items[j].0 < *id {
                j += 1;
            }
            let cap = if j < denominator.items.len() && denominator.items[j].0 == *id {
                &denominator.items[j].1
            } else {
                &Dec::ZERO
            };
            if !cap.is_positive() {
                return Dec::PosInf;
            }
            let share = qty.div(cap, prec);
            best = match best {
                None => Some(share),
                Some(prev) => Some(if share > prev { share } else { prev }),
            };
        }
        best.unwrap_or(Dec::ZERO)
    }

    /// Overlay `overrides` onto `self` (matches `denominator_values.update(quota.limit.as_dict())`).
    pub fn overlay(&self, overrides: &Self) -> Self {
        let mut out = SmallVec::with_capacity(self.items.len().max(overrides.items.len()));
        let (mut i, mut j) = (0, 0);
        while i < self.items.len() && j < overrides.items.len() {
            let (ka, va) = &self.items[i];
            let (kb, vb) = &overrides.items[j];
            match ka.cmp(kb) {
                Ordering::Less => {
                    out.push((*ka, va.clone()));
                    i += 1;
                }
                Ordering::Greater => {
                    out.push((*kb, vb.clone()));
                    j += 1;
                }
                Ordering::Equal => {
                    out.push((*kb, vb.clone()));
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < self.items.len() {
            out.push(self.items[i].clone());
            i += 1;
        }
        while j < overrides.items.len() {
            out.push(overrides.items[j].clone());
            j += 1;
        }
        Self { items: out }
    }

    /// `prices_cover(requested)` matching `CapacityCell.prices_cover`.
    pub fn prices_cover(&self, requested: &Self) -> bool {
        let mut i = 0;
        for (id, qty) in &requested.items {
            if qty.is_zero() {
                continue;
            }
            while i < self.items.len() && self.items[i].0 < *id {
                i += 1;
            }
            if i >= self.items.len() || self.items[i].0 != *id {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug)]
pub struct Quota {
    pub scope: IdentityScope,
    pub limit: ResourceVector,
    pub weight: Dec,
}

#[derive(Clone, Debug)]
pub struct Budget {
    pub scope: IdentityScope,
    pub limit: Dec,
    pub spent: Dec,
    pub currency: String,
    pub accelerator_hour_limits: ResourceVector,
    pub accelerator_hours_spent: ResourceVector,
    pub hard_limit: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointPolicy {
    pub mode: CheckpointMode,
    pub grace_period_seconds: i64,
    pub checkpoint_interval_seconds: Option<i64>,
    pub allow_forced_termination: bool,
}

impl Default for CheckpointPolicy {
    fn default() -> Self {
        Self {
            mode: CheckpointMode::None,
            grace_period_seconds: 0,
            checkpoint_interval_seconds: None,
            allow_forced_termination: false,
        }
    }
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
    pub resources_per_replica: ResourceVector,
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
    pub cell_group_count: usize,
    pub worker_count: usize,
    pub worker_resource_scope: WorkerResourceScope,
    pub placement: PlacementMode,
    pub allowed_label_combinations: Vec<Vec<(String, String)>>,
    pub tpu_chip_count: Option<i64>,
    pub tpu_chip_indexes: Option<Vec<i64>>,
}

#[derive(Clone, Debug)]
pub struct CapacityCell {
    pub cell_id: String,
    pub capacity: ResourceVector,
    pub capacity_class: CapacityClass,
    pub labels: Vec<(String, String)>,
    pub topology: Vec<(String, String)>,
    pub runtimes: FxHashSet<String>,
    pub unit_prices: ResourceVector,
    pub route_priority: i64,
    pub startup_latency_seconds: i64,
    pub max_replica_resources: Option<ResourceVector>,
    pub max_gang_replicas: Option<i64>,
    pub exclusive_workloads: bool,
    pub autoscale_request_workload_id: Option<String>,
    pub enabled: bool,
    pub worker_count: usize,
    pub chip_sharing: bool,
    pub chips_per_host: Option<i64>,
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

/// Lexicographic cell score; lower values are preferred.
/// Field declaration order matches Python `PlacementScore` exactly.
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
