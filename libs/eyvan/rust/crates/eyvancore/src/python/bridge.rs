// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Single-pass PyO3 FFI bridge for `eyvancore._native`.

use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyFrozenSet, PyInt, PyIterator, PyList, PyString, PyTuple};
use pyo3::IntoPyObjectExt;
use rustc_hash::FxHashSet;

use crate::decimal::Dec;
use crate::models::{
    ActiveLease, Budget, CapacityCell, CapacityClass, CapacityLease, CheckpointMode,
    CheckpointPolicy, FastVec, IdentityScope, PlacementMode, PlacementScore, PriorityBand, Quota,
    ResourceGang, ResourceInterner, ResourceVector, SchedulingResult, SchedulingSnapshot,
    WorkerResourceScope, WorkloadIdentity, WorkloadSpec,
};
use crate::scheduler::Scheduler;
use crate::tpu_chips;

fn py_val_err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

macro_rules! attr {
    ($py:expr, $obj:expr, $name:literal) => {
        $obj.getattr(intern!($py, $name))?
    };
    ($py:expr, $obj:expr, $name:literal, $ty:ty) => {
        $obj.getattr(intern!($py, $name))?.extract::<$ty>()?
    };
}

macro_rules! py_tuple {
    ($py:expr, $($elem:expr),+ $(,)?) => {{
        let elems: [Py<PyAny>; _] = [$($elem.into_py_any($py)?),+];
        PyTuple::new($py, elems)
    }};
}

fn for_each_py<'py>(
    obj: &Bound<'py, PyAny>,
    mut f: impl FnMut(&Bound<'py, PyAny>) -> PyResult<()>,
) -> PyResult<()> {
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        for i in 0..tuple.len() {
            f(tuple.get_borrowed_item(i)?.as_any())?;
        }
    } else if let Ok(list) = obj.cast::<PyList>() {
        for item in list.iter() {
            f(&item)?;
        }
    } else {
        for item in PyIterator::from_object(obj)? {
            f(&item?)?;
        }
    }
    Ok(())
}

fn collect_py<'py, T>(
    obj: &Bound<'py, PyAny>,
    mut f: impl FnMut(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    let mut out = Vec::with_capacity(obj.len().unwrap_or(0));
    for_each_py(obj, |item| {
        out.push(f(item)?);
        Ok(())
    })?;
    Ok(out)
}

fn collect_opt_py<'py, T>(
    opt: Option<&Bound<'py, PyAny>>,
    f: impl FnMut(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    opt.map_or_else(|| Ok(Vec::new()), |o| collect_py(o, f))
}

fn py_list<'py, 'a, T, O: IntoPyObject<'py>>(
    py: Python<'py>,
    items: &'a [T],
    mut f: impl FnMut(&'a T) -> PyResult<O>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for item in items {
        list.append(f(item)?)?;
    }
    Ok(list)
}

fn parse_enum<T>(obj: &Bound<'_, PyAny>, parse: fn(&str) -> Result<T, String>) -> PyResult<T> {
    if let Ok(s) = obj.cast::<PyString>() {
        return parse(s.to_str()?).map_err(py_val_err);
    }
    let val = obj.getattr(intern!(obj.py(), "value"))?;
    parse(val.cast::<PyString>()?.to_str()?).map_err(py_val_err)
}

#[inline]
fn extract_str(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    match obj.cast::<PyString>() {
        Ok(s) => Ok(s.to_str()?.to_owned()),
        Err(_) => obj.extract(),
    }
}

#[inline]
fn extract_dec(obj: &Bound<'_, PyAny>) -> PyResult<Dec> {
    if obj.is_exact_instance_of::<PyInt>() {
        if let Ok(v) = obj.extract::<i64>() {
            return Ok(Dec::from_i64(v));
        }
    }
    Dec::parse(obj.str()?.to_str()?).map_err(py_val_err)
}

fn extract_fast_vec(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    interner: &mut ResourceInterner,
) -> PyResult<FastVec> {
    let items_attr = attr!(py, obj, "_items");
    let tuple = items_attr.cast::<PyTuple>()?;
    let mut out = smallvec::SmallVec::with_capacity(tuple.len());
    let mut sorted = true;
    for i in 0..tuple.len() {
        let entry = tuple.get_borrowed_item(i)?;
        let pair = entry.cast::<PyTuple>()?;
        let id = interner.intern_name(pair.get_borrowed_item(0)?.cast::<PyString>()?.to_str()?);
        let qty = extract_dec(pair.get_borrowed_item(1)?.as_any())?;
        sorted &= out.last().is_none_or(|&(prev, _)| id >= prev);
        out.push((id, qty));
    }
    if !sorted {
        out.sort_unstable_by_key(|&(id, _)| id);
    }
    Ok(FastVec { items: out })
}

fn for_each_pair<'py>(
    obj: &Bound<'py, PyAny>,
    mut f: impl FnMut(&Bound<'py, PyAny>, &Bound<'py, PyAny>) -> PyResult<()>,
) -> PyResult<()> {
    for_each_py(obj, |entry| {
        if let Ok(pair) = entry.cast::<PyTuple>() {
            f(
                pair.get_borrowed_item(0)?.as_any(),
                pair.get_borrowed_item(1)?.as_any(),
            )
        } else {
            let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = entry.extract()?;
            f(&k, &v)
        }
    })
}

fn extract_str_pairs(
    obj: &Bound<'_, PyAny>,
    filter: Option<&FxHashSet<&str>>,
) -> PyResult<Vec<(String, String)>> {
    let mut out = Vec::new();
    for_each_pair(obj, |k, v| {
        if let Some(wanted) = filter {
            if let Ok(ks) = k.cast::<PyString>() {
                let s = ks.to_str()?;
                if wanted.contains(s) {
                    out.push((s.to_owned(), extract_str(v)?));
                }
                return Ok(());
            }
            let ks = extract_str(k)?;
            if wanted.contains(ks.as_str()) {
                out.push((ks, extract_str(v)?));
            }
        } else {
            out.push((extract_str(k)?, extract_str(v)?));
        }
        Ok(())
    })?;
    Ok(out)
}

fn extract_label_sets(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(String, Vec<String>)>> {
    let mut out = Vec::new();
    for_each_pair(obj, |k, v| {
        out.push((extract_str(k)?, v.extract()?));
        Ok(())
    })?;
    Ok(out)
}

fn extract_scope(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<IdentityScope> {
    Ok(IdentityScope {
        tenant_id: attr!(py, obj, "tenant_id", String),
        project_id: attr!(py, obj, "project_id", Option<String>),
        principal_id: attr!(py, obj, "principal_id", Option<String>),
    })
}

fn extract_identity(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<WorkloadIdentity> {
    Ok(WorkloadIdentity {
        tenant_id: attr!(py, obj, "tenant_id", String),
        project_id: attr!(py, obj, "project_id", String),
        principal_id: attr!(py, obj, "principal_id", String),
    })
}

fn extract_checkpoint_policy(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<CheckpointPolicy> {
    Ok(CheckpointPolicy {
        mode: parse_enum(&attr!(py, obj, "mode"), CheckpointMode::parse)?,
        grace_period_seconds: attr!(py, obj, "grace_period_seconds", i64),
        checkpoint_interval_seconds: attr!(py, obj, "checkpoint_interval_seconds", Option<i64>),
        allow_forced_termination: attr!(py, obj, "allow_forced_termination", bool),
    })
}

fn extract_workload(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    interner: &mut ResourceInterner,
) -> PyResult<WorkloadSpec> {
    let identity = extract_identity(py, &attr!(py, obj, "identity"))?;
    let scopes = identity.scopes();
    let gangs = collect_py(&attr!(py, obj, "gangs"), |g| {
        Ok(ResourceGang {
            gang_id: attr!(py, g, "gang_id", String),
            replicas: attr!(py, g, "replicas", i64),
            resources_per_replica: extract_fast_vec(
                py,
                &attr!(py, g, "resources_per_replica"),
                interner,
            )?,
            required_topology: extract_str_pairs(&attr!(py, g, "required_topology"), None)?,
        })
    })?;
    let mut allowed_mask = 0u8;
    for_each_py(&attr!(py, obj, "allowed_capacity_classes"), |item| {
        allowed_mask |= parse_enum(item, CapacityClass::parse)?.bit();
        Ok(())
    })?;
    Ok(WorkloadSpec {
        workload_id: attr!(py, obj, "workload_id", String),
        identity,
        gangs,
        priority: PriorityBand::from_i32(attr!(py, obj, "priority", i32)).map_err(py_val_err)?,
        attempt: attr!(py, obj, "attempt", i64),
        generation: attr!(py, obj, "generation", i64),
        queue_position: attr!(py, obj, "queue_position", i64),
        runtime: attr!(py, obj, "runtime", Option<String>),
        required_labels: extract_str_pairs(&attr!(py, obj, "required_labels"), None)?,
        preferred_labels: extract_str_pairs(&attr!(py, obj, "preferred_labels"), None)?,
        allowed_label_values: extract_label_sets(&attr!(py, obj, "allowed_label_values"))?,
        denied_label_values: extract_label_sets(&attr!(py, obj, "denied_label_values"))?,
        preferred_cells: attr!(py, obj, "preferred_cells", Vec<String>),
        allowed_capacity_classes_mask: allowed_mask,
        capacity_class_preference: collect_py(
            &attr!(py, obj, "capacity_class_preference"),
            |item| parse_enum(item, CapacityClass::parse),
        )?,
        checkpoint_policy: extract_checkpoint_policy(py, &attr!(py, obj, "checkpoint_policy"))?,
        estimated_duration_seconds: attr!(py, obj, "estimated_duration_seconds", i64),
        revocable: attr!(py, obj, "revocable", bool),
        may_preempt: attr!(py, obj, "may_preempt", bool),
        cell_group_count: attr!(py, obj, "cell_group_count", usize),
        worker_count: attr!(py, obj, "worker_count", usize),
        worker_resource_scope: parse_enum(
            &attr!(py, obj, "worker_resource_scope"),
            WorkerResourceScope::parse,
        )?,
        placement: parse_enum(&attr!(py, obj, "placement"), PlacementMode::parse)?,
        allowed_label_combinations: collect_py(
            &attr!(py, obj, "allowed_label_combinations"),
            |item| extract_str_pairs(item, None),
        )?,
        tpu_chip_count: attr!(py, obj, "tpu_chip_count", Option<i64>),
        tpu_chip_indexes: attr!(py, obj, "tpu_chip_indexes", Option<Vec<i64>>),
        total_resources: FastVec::empty(),
        allocation_resources: FastVec::empty(),
        scopes,
    })
}

struct CellExtractFilter<'a> {
    label_keys: FxHashSet<&'a str>,
    topology_keys: FxHashSet<&'a str>,
    need_runtimes: bool,
    need_chip_sharing: bool,
    need_exclusive: bool,
    has_workloads: bool,
    has_leases: bool,
    single_atomic_wc: Option<usize>,
}

impl<'a> CellExtractFilter<'a> {
    fn new(workloads: &'a [WorkloadSpec], has_leases: bool) -> Self {
        let mut label_keys = FxHashSet::default();
        let mut topology_keys = FxHashSet::default();
        let mut need_runtimes = false;
        let mut need_chip_sharing = false;
        for w in workloads {
            need_runtimes |= w.runtime.is_some();
            need_chip_sharing |= w.tpu_chip_count.is_some();
            for (k, _) in w.required_labels.iter().chain(&w.preferred_labels) {
                label_keys.insert(k.as_str());
            }
            for (k, _) in w.allowed_label_values.iter().chain(&w.denied_label_values) {
                label_keys.insert(k.as_str());
            }
            for combo in &w.allowed_label_combinations {
                label_keys.extend(combo.iter().map(|(k, _)| k.as_str()));
            }
            for g in &w.gangs {
                topology_keys.extend(g.required_topology.iter().map(|(k, _)| k.as_str()));
            }
        }
        let single_atomic_wc = (!has_leases
            && workloads.len() == 1
            && workloads[0].placement == PlacementMode::Atomic
            && workloads[0].tpu_chip_count.is_none())
        .then(|| workloads[0].worker_count);
        Self {
            label_keys,
            topology_keys,
            need_runtimes,
            need_chip_sharing,
            need_exclusive: has_leases || workloads.len() > 1,
            has_workloads: !workloads.is_empty(),
            has_leases,
            single_atomic_wc,
        }
    }
}

fn minimal_cell(
    cell_id: String,
    capacity: FastVec,
    enabled: bool,
    worker_count: usize,
) -> CapacityCell {
    CapacityCell {
        cell_id,
        capacity,
        unit_prices: None,
        max_replica_resources: None,
        capacity_class: CapacityClass::OnDemand,
        labels: Vec::new(),
        topology: Vec::new(),
        runtimes: None,
        route_priority: 0,
        startup_latency_seconds: 0,
        max_gang_replicas: None,
        exclusive_workloads: false,
        autoscale_request_workload_id: None,
        enabled,
        worker_count,
        chip_sharing: false,
        chips_per_host: None,
        alive: true,
    }
}

fn extract_cell(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    filter: &CellExtractFilter<'_>,
    interner: &mut ResourceInterner,
) -> PyResult<CapacityCell> {
    let cell_id = extract_str(&attr!(py, obj, "cell_id"))?;
    let enabled: bool = attr!(py, obj, "enabled", bool);
    if !filter.has_workloads || !enabled {
        let cap = if filter.has_leases {
            extract_fast_vec(py, &attr!(py, obj, "capacity"), interner)?
        } else {
            FastVec::empty()
        };
        return Ok(minimal_cell(cell_id, cap, enabled, 1));
    }
    let worker_count: usize = attr!(py, obj, "worker_count", usize);
    if filter.single_atomic_wc.is_some_and(|wc| wc != worker_count) {
        return Ok(minimal_cell(cell_id, FastVec::empty(), true, worker_count));
    }
    let capacity = extract_fast_vec(py, &attr!(py, obj, "capacity"), interner)?;
    let capacity_class = parse_enum(&attr!(py, obj, "capacity_class"), CapacityClass::parse)?;
    let labels = if filter.label_keys.is_empty() {
        Vec::new()
    } else {
        extract_str_pairs(&attr!(py, obj, "labels"), Some(&filter.label_keys))?
    };
    let topology = if filter.topology_keys.is_empty() {
        Vec::new()
    } else {
        extract_str_pairs(&attr!(py, obj, "topology"), Some(&filter.topology_keys))?
    };
    let runtimes = if filter.need_runtimes {
        let rt_obj = attr!(py, obj, "runtimes");
        let mut set = FxHashSet::default();
        if let Ok(fs) = rt_obj.cast::<PyFrozenSet>() {
            set.reserve(fs.len());
            for rt in fs.iter() {
                set.insert(extract_str(&rt)?);
            }
        } else {
            for_each_py(&rt_obj, |rt| {
                set.insert(extract_str(rt)?);
                Ok(())
            })?;
        }
        (!set.is_empty()).then(|| Box::new(set))
    } else {
        None
    };
    let prices = extract_fast_vec(py, &attr!(py, obj, "unit_prices"), interner)?;
    let max_rep = attr!(py, obj, "max_replica_resources");
    let auto_id = attr!(py, obj, "autoscale_request_workload_id");
    let (chip_sharing, chips_per_host) = if filter.need_chip_sharing {
        (
            attr!(py, obj, "chip_sharing", bool),
            attr!(py, obj, "chips_per_host", Option<i64>),
        )
    } else {
        (false, None)
    };
    Ok(CapacityCell {
        cell_id,
        capacity,
        unit_prices: (!prices.is_empty()).then(|| Box::new(prices)),
        max_replica_resources: (!max_rep.is_none())
            .then(|| extract_fast_vec(py, &max_rep, interner).map(Box::new))
            .transpose()?,
        capacity_class,
        labels,
        topology,
        runtimes,
        route_priority: attr!(py, obj, "route_priority", i64),
        startup_latency_seconds: attr!(py, obj, "startup_latency_seconds", i64),
        max_gang_replicas: attr!(py, obj, "max_gang_replicas", Option<i64>),
        exclusive_workloads: filter.need_exclusive && attr!(py, obj, "exclusive_workloads", bool),
        autoscale_request_workload_id: (!auto_id.is_none())
            .then(|| extract_str(&auto_id).map(String::into_boxed_str))
            .transpose()?,
        enabled,
        worker_count,
        chip_sharing,
        chips_per_host,
        alive: true,
    })
}

fn extract_lease(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    has_budgets: bool,
    interner: &mut ResourceInterner,
) -> PyResult<ActiveLease> {
    let scopes = extract_identity(py, &attr!(py, obj, "identity"))?.scopes();
    Ok(ActiveLease {
        lease_id: attr!(py, obj, "lease_id", String),
        workload_id: attr!(py, obj, "workload_id", String),
        attempt: attr!(py, obj, "attempt", i64),
        cell_id: attr!(py, obj, "cell_id", String),
        cell_idx: 0,
        resources: extract_fast_vec(py, &attr!(py, obj, "resources"), interner)?,
        resource_hours_reserved: if has_budgets {
            extract_fast_vec(py, &attr!(py, obj, "resource_hours_reserved"), interner)?
        } else {
            FastVec::empty()
        },
        priority: PriorityBand::from_i32(attr!(py, obj, "priority", i32)).map_err(py_val_err)?,
        reserved_cost: extract_dec(&attr!(py, obj, "reserved_cost"))?,
        checkpoint_policy: extract_checkpoint_policy(py, &attr!(py, obj, "checkpoint_policy"))?,
        revocable: attr!(py, obj, "revocable", bool),
        tpu_chips: attr!(py, obj, "tpu_chips", Vec<i64>),
        scopes,
    })
}

fn rv_to_py<'py>(py: Python<'py>, rv: &ResourceVector) -> PyResult<Bound<'py, PyList>> {
    py_list(py, &rv.items, |(k, v)| Ok((k.as_str(), v.to_sci_string())))
}

fn lease_to_py<'py>(py: Python<'py>, l: &CapacityLease) -> PyResult<Bound<'py, PyTuple>> {
    py_tuple!(
        py,
        l.lease_id.as_str(),
        l.workload_id.as_str(),
        l.attempt,
        (
            l.identity.tenant_id.as_str(),
            l.identity.project_id.as_str(),
            l.identity.principal_id.as_str()
        ),
        l.cell_id.as_str(),
        rv_to_py(py, &l.resources)?,
        l.priority.as_i32(),
        l.hourly_cost.to_sci_string(),
        l.reserved_cost.to_sci_string(),
        rv_to_py(py, &l.resource_hours_reserved)?,
        (
            l.checkpoint_policy.mode.as_str(),
            l.checkpoint_policy.grace_period_seconds,
            l.checkpoint_policy.checkpoint_interval_seconds,
            l.checkpoint_policy.allow_forced_termination,
        ),
        l.revocable,
        l.fencing_epoch,
        PyTuple::new(py, &l.tpu_chips)?,
    )
}

fn score_to_py<'py>(py: Python<'py>, s: &PlacementScore) -> PyResult<Bound<'py, PyTuple>> {
    py_tuple!(
        py,
        s.preferred_cell_rank,
        s.preferred_label_misses,
        s.route_priority,
        s.capacity_class_rank,
        s.startup_latency_seconds,
        s.cost_unknown,
        s.estimated_cost.to_sci_string(),
        s.fractional_waste.to_sci_string(),
        s.cell_id.as_str(),
    )
}

fn result_to_py<'py>(py: Python<'py>, r: SchedulingResult) -> PyResult<Bound<'py, PyTuple>> {
    let placements = py_list(py, &r.placements, |p| {
        py_tuple!(
            py,
            p.workload_id.as_str(),
            lease_to_py(py, &p.lease)?,
            score_to_py(py, &p.score)?,
            py_list(py, &p.member_leases, |m| lease_to_py(py, m))?,
        )
    })?;
    let preemptions = py_list(py, &r.preemptions, |p| {
        py_tuple!(
            py,
            p.workload_id.as_str(),
            p.cell_id.as_str(),
            py_list(py, &p.victims, |v| {
                py_tuple!(
                    py,
                    v.lease_id.as_str(),
                    v.workload_id.as_str(),
                    v.action.as_str(),
                    v.grace_period_seconds
                )
            })?,
            lease_to_py(py, &p.replacement_lease)?,
            score_to_py(py, &p.score)?,
        )
    })?;
    let infeasibilities = py_list(py, &r.infeasibilities, |i| {
        py_tuple!(
            py,
            i.workload_id.as_str(),
            i.code.as_str(),
            i.message.as_str(),
            py_list(py, &i.cells, |c| py_tuple!(
                py,
                c.cell_id.as_str(),
                c.code.as_str(),
                c.message.as_str()
            ))?,
        )
    })?;
    py_tuple!(
        py,
        placements,
        preemptions,
        infeasibilities,
        PyList::new(py, &r.considered_order)?
    )
}

#[pyfunction]
fn allowed_chip_counts<'py>(py: Python<'py>, chips_per_host: i64) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, tpu_chips::allowed_chip_counts(chips_per_host))
}

#[pyfunction]
fn chip_request_error(
    count: i64,
    indexes: Option<Vec<i64>>,
    total_chips: i64,
    chips_per_host: i64,
) -> Option<String> {
    tpu_chips::chip_request_error(count, indexes.as_deref(), total_chips, chips_per_host)
}

#[pyfunction]
fn pick_chips<'py>(
    py: Python<'py>,
    free: &Bound<'py, PyAny>,
    count: i64,
    indexes: Option<Vec<i64>>,
    total_chips: i64,
    chips_per_host: i64,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let mut free_set = FxHashSet::default();
    for_each_py(free, |item| {
        free_set.insert(item.extract::<i64>()?);
        Ok(())
    })?;
    let chosen = py.detach(|| {
        tpu_chips::pick_chips(
            &free_set,
            count,
            indexes.as_deref(),
            total_chips,
            chips_per_host,
        )
    });
    chosen.map(|c| PyTuple::new(py, c)).transpose()
}

#[pyfunction]
#[pyo3(signature = (currency, workloads, cells, leases=None, quotas=None, budgets=None, prec=28))]
#[allow(clippy::too_many_arguments)]
fn schedule_snapshot<'py>(
    py: Python<'py>,
    currency: &str,
    workloads: &Bound<'py, PyAny>,
    cells: &Bound<'py, PyAny>,
    leases: Option<&Bound<'py, PyAny>>,
    quotas: Option<&Bound<'py, PyAny>>,
    budgets: Option<&Bound<'py, PyAny>>,
    prec: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let scheduler = Scheduler::new(currency, prec).map_err(py_val_err)?;
    let mut interner = ResourceInterner::default();
    let rust_workloads = collect_py(workloads, |i| extract_workload(py, i, &mut interner))?;
    let rust_budgets = collect_opt_py(budgets, |obj| {
        Ok(Budget {
            scope: extract_scope(py, &attr!(py, obj, "scope"))?,
            limit: extract_dec(&attr!(py, obj, "limit"))?,
            spent: extract_dec(&attr!(py, obj, "spent"))?,
            currency: attr!(py, obj, "currency", String),
            accelerator_hour_limits: extract_fast_vec(
                py,
                &attr!(py, obj, "accelerator_hour_limits"),
                &mut interner,
            )?,
            accelerator_hours_spent: extract_fast_vec(
                py,
                &attr!(py, obj, "accelerator_hours_spent"),
                &mut interner,
            )?,
            hard_limit: attr!(py, obj, "hard_limit", bool),
        })
    })?;
    let has_budgets = !rust_budgets.is_empty();
    let rust_leases = collect_opt_py(leases, |i| extract_lease(py, i, has_budgets, &mut interner))?;
    let rust_quotas = collect_opt_py(quotas, |obj| {
        Ok(Quota {
            scope: extract_scope(py, &attr!(py, obj, "scope"))?,
            limit: extract_fast_vec(py, &attr!(py, obj, "limit"), &mut interner)?,
            weight: extract_dec(&attr!(py, obj, "weight"))?,
        })
    })?;
    let filter = CellExtractFilter::new(&rust_workloads, !rust_leases.is_empty());
    let rust_cells = collect_py(cells, |i| extract_cell(py, i, &filter, &mut interner))?;
    let snap = SchedulingSnapshot {
        interner,
        workloads: rust_workloads,
        cells: rust_cells,
        leases: rust_leases,
        quotas: rust_quotas,
        budgets: rust_budgets,
    };
    let result = py.detach(|| scheduler.schedule(snap)).map_err(py_val_err)?;
    result_to_py(py, result)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("SUPPORTS_MAY_PREEMPT", true)?;
    m.add_function(wrap_pyfunction!(allowed_chip_counts, m)?)?;
    m.add_function(wrap_pyfunction!(chip_request_error, m)?)?;
    m.add_function(wrap_pyfunction!(pick_chips, m)?)?;
    m.add_function(wrap_pyfunction!(schedule_snapshot, m)?)?;
    Ok(())
}
