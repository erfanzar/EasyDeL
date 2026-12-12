// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Single-pass PyO3 FFI bridge for `eyvancore._native`.
//!
//! Extracts immutable Python domain snapshots once per scheduling pass using interned
//! attribute lookups, releases the GIL via `py.detach` while executing the pure-Rust
//! scheduler core, and returns compact plain Python tuples for thin materialization.

use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyFrozenSet, PyInt, PyIterator, PyList, PyString, PyTuple};
use rustc_hash::FxHashSet;

use crate::decimal::Dec;
use crate::models::{
    Budget, CapacityCell, CapacityClass, CapacityLease, CellInfeasibility, CheckpointMode,
    CheckpointPolicy, IdentityScope, Infeasibility, PlacementDecision, PlacementMode,
    PlacementScore, PreemptionPlan, PreemptionVictim, PriorityBand, Quota, ResourceGang,
    ResourceVector, SchedulingResult, WorkerResourceScope, WorkloadIdentity, WorkloadSpec,
};
use crate::scheduler::Scheduler;
use crate::tpu_chips;

fn to_py_value_err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

fn extract_str_enum<'py>(obj: &Bound<'py, PyAny>) -> PyResult<String> {
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(s.to_str()?.to_string());
    }
    let val = obj.getattr(intern!(obj.py(), "value"))?;
    val.extract::<String>()
}

fn extract_dec(obj: &Bound<'_, PyAny>) -> PyResult<Dec> {
    if obj.is_exact_instance_of::<PyInt>() {
        if let Ok(v) = obj.extract::<i64>() {
            return Ok(Dec::from_i64(v));
        }
    }
    let s = obj.str()?;
    Dec::parse(s.to_str()?).map_err(to_py_value_err)
}

fn extract_resource_vector(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<ResourceVector> {
    let items_attr = obj.getattr(intern!(py, "_items"))?;
    let tuple = items_attr.cast::<PyTuple>()?;
    let len = tuple.len();
    if len == 0 {
        return Ok(ResourceVector::default());
    }
    let mut items = Vec::with_capacity(len);
    for entry in tuple.iter() {
        let pair = entry.cast::<PyTuple>()?;
        let name: String = pair.get_item(0)?.extract()?;
        let qty = extract_dec(&pair.get_item(1)?)?;
        items.push((name, qty));
    }
    Ok(ResourceVector { items })
}

fn extract_str_pairs(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(String, String)>> {
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        if tuple.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(tuple.len());
        for entry in tuple.iter() {
            let pair = entry.cast::<PyTuple>()?;
            out.push((
                pair.get_item(0)?.extract::<String>()?,
                pair.get_item(1)?.extract::<String>()?,
            ));
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for entry in PyIterator::from_object(obj)? {
        let entry = entry?;
        let pair: (String, String) = entry.extract()?;
        out.push(pair);
    }
    Ok(out)
}

fn extract_label_sets(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(String, Vec<String>)>> {
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        if tuple.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(tuple.len());
        for entry in tuple.iter() {
            let pair = entry.cast::<PyTuple>()?;
            let key: String = pair.get_item(0)?.extract()?;
            let vals_obj = pair.get_item(1)?;
            let vals: Vec<String> = vals_obj.extract()?;
            out.push((key, vals));
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for entry in PyIterator::from_object(obj)? {
        let entry = entry?;
        let (key, vals): (String, Vec<String>) = entry.extract()?;
        out.push((key, vals));
    }
    Ok(out)
}

fn extract_scope(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<IdentityScope> {
    let tenant_id: String = obj.getattr(intern!(py, "tenant_id"))?.extract()?;
    let project_id: Option<String> = obj.getattr(intern!(py, "project_id"))?.extract()?;
    let principal_id: Option<String> = obj.getattr(intern!(py, "principal_id"))?.extract()?;
    Ok(IdentityScope {
        tenant_id,
        project_id,
        principal_id,
    })
}

fn extract_identity(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<WorkloadIdentity> {
    Ok(WorkloadIdentity {
        tenant_id: obj.getattr(intern!(py, "tenant_id"))?.extract()?,
        project_id: obj.getattr(intern!(py, "project_id"))?.extract()?,
        principal_id: obj.getattr(intern!(py, "principal_id"))?.extract()?,
    })
}

fn extract_checkpoint_policy(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<CheckpointPolicy> {
    let mode_str = extract_str_enum(&obj.getattr(intern!(py, "mode"))?)?;
    let mode = CheckpointMode::parse(&mode_str).map_err(to_py_value_err)?;
    let grace_period_seconds: i64 = obj
        .getattr(intern!(py, "grace_period_seconds"))?
        .extract()?;
    let checkpoint_interval_seconds: Option<i64> = obj
        .getattr(intern!(py, "checkpoint_interval_seconds"))?
        .extract()?;
    let allow_forced_termination: bool = obj
        .getattr(intern!(py, "allow_forced_termination"))?
        .extract()?;
    Ok(CheckpointPolicy {
        mode,
        grace_period_seconds,
        checkpoint_interval_seconds,
        allow_forced_termination,
    })
}

fn extract_workload(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<WorkloadSpec> {
    let workload_id: String = obj.getattr(intern!(py, "workload_id"))?.extract()?;
    let identity = extract_identity(py, &obj.getattr(intern!(py, "identity"))?)?;

    let gangs_obj = obj.getattr(intern!(py, "gangs"))?;
    let mut gangs = Vec::new();
    for gang_item in PyIterator::from_object(&gangs_obj)? {
        let g = gang_item?;
        gangs.push(ResourceGang {
            gang_id: g.getattr(intern!(py, "gang_id"))?.extract()?,
            replicas: g.getattr(intern!(py, "replicas"))?.extract()?,
            resources_per_replica: extract_resource_vector(
                py,
                &g.getattr(intern!(py, "resources_per_replica"))?,
            )?,
            required_topology: extract_str_pairs(&g.getattr(intern!(py, "required_topology"))?)?,
        });
    }

    let priority_i32: i32 = obj.getattr(intern!(py, "priority"))?.extract()?;
    let priority = PriorityBand::from_i32(priority_i32).map_err(to_py_value_err)?;
    let attempt: i64 = obj.getattr(intern!(py, "attempt"))?.extract()?;
    let generation: i64 = obj.getattr(intern!(py, "generation"))?.extract()?;
    let queue_position: i64 = obj.getattr(intern!(py, "queue_position"))?.extract()?;
    let runtime: Option<String> = obj.getattr(intern!(py, "runtime"))?.extract()?;
    let required_labels = extract_str_pairs(&obj.getattr(intern!(py, "required_labels"))?)?;
    let preferred_labels = extract_str_pairs(&obj.getattr(intern!(py, "preferred_labels"))?)?;
    let allowed_label_values =
        extract_label_sets(&obj.getattr(intern!(py, "allowed_label_values"))?)?;
    let denied_label_values =
        extract_label_sets(&obj.getattr(intern!(py, "denied_label_values"))?)?;
    let preferred_cells: Vec<String> = obj.getattr(intern!(py, "preferred_cells"))?.extract()?;

    let mut allowed_mask: u8 = 0;
    for cls_item in PyIterator::from_object(&obj.getattr(intern!(py, "allowed_capacity_classes"))?)?
    {
        let cls_str = extract_str_enum(&cls_item?)?;
        let cls = CapacityClass::parse(&cls_str).map_err(to_py_value_err)?;
        allowed_mask |= cls.bit();
    }

    let mut capacity_class_preference = Vec::new();
    for cls_item in
        PyIterator::from_object(&obj.getattr(intern!(py, "capacity_class_preference"))?)?
    {
        let cls_str = extract_str_enum(&cls_item?)?;
        capacity_class_preference.push(CapacityClass::parse(&cls_str).map_err(to_py_value_err)?);
    }

    let checkpoint_policy =
        extract_checkpoint_policy(py, &obj.getattr(intern!(py, "checkpoint_policy"))?)?;
    let estimated_duration_seconds: i64 = obj
        .getattr(intern!(py, "estimated_duration_seconds"))?
        .extract()?;
    let revocable: bool = obj.getattr(intern!(py, "revocable"))?.extract()?;
    let cell_group_count: usize = obj.getattr(intern!(py, "cell_group_count"))?.extract()?;
    let worker_count: usize = obj.getattr(intern!(py, "worker_count"))?.extract()?;
    let scope_str = extract_str_enum(&obj.getattr(intern!(py, "worker_resource_scope"))?)?;
    let worker_resource_scope = WorkerResourceScope::parse(&scope_str).map_err(to_py_value_err)?;
    let placement_str = extract_str_enum(&obj.getattr(intern!(py, "placement"))?)?;
    let placement = PlacementMode::parse(&placement_str).map_err(to_py_value_err)?;

    let combos_obj = obj.getattr(intern!(py, "allowed_label_combinations"))?;
    let mut allowed_label_combinations = Vec::new();
    if let Ok(tuple) = combos_obj.cast::<PyTuple>() {
        if !tuple.is_empty() {
            allowed_label_combinations.reserve(tuple.len());
            for item in tuple.iter() {
                allowed_label_combinations.push(extract_str_pairs(&item)?);
            }
        }
    } else {
        for item in PyIterator::from_object(&combos_obj)? {
            allowed_label_combinations.push(extract_str_pairs(&item?)?);
        }
    }

    let tpu_chip_count: Option<i64> = obj.getattr(intern!(py, "tpu_chip_count"))?.extract()?;
    let tpu_chip_indexes: Option<Vec<i64>> =
        obj.getattr(intern!(py, "tpu_chip_indexes"))?.extract()?;

    Ok(WorkloadSpec {
        workload_id,
        identity,
        gangs,
        priority,
        attempt,
        generation,
        queue_position,
        runtime,
        required_labels,
        preferred_labels,
        allowed_label_values,
        denied_label_values,
        preferred_cells,
        allowed_capacity_classes_mask: allowed_mask,
        capacity_class_preference,
        checkpoint_policy,
        estimated_duration_seconds,
        revocable,
        cell_group_count,
        worker_count,
        worker_resource_scope,
        placement,
        allowed_label_combinations,
        tpu_chip_count,
        tpu_chip_indexes,
    })
}

struct CellExtractFilter<'a> {
    label_keys: FxHashSet<&'a str>,
    topology_keys: FxHashSet<&'a str>,
    need_runtimes: bool,
    need_chip_sharing: bool,
    has_workloads: bool,
}

impl<'a> CellExtractFilter<'a> {
    fn from_workloads(workloads: &'a [WorkloadSpec]) -> Self {
        let mut label_keys = FxHashSet::default();
        let mut topology_keys = FxHashSet::default();
        let mut need_runtimes = false;
        let mut need_chip_sharing = false;
        for w in workloads {
            if w.runtime.is_some() {
                need_runtimes = true;
            }
            if w.tpu_chip_count.is_some() {
                need_chip_sharing = true;
            }
            for (k, _) in &w.required_labels {
                label_keys.insert(k.as_str());
            }
            for (k, _) in &w.preferred_labels {
                label_keys.insert(k.as_str());
            }
            for (k, _) in &w.allowed_label_values {
                label_keys.insert(k.as_str());
            }
            for (k, _) in &w.denied_label_values {
                label_keys.insert(k.as_str());
            }
            for combo in &w.allowed_label_combinations {
                for (k, _) in combo {
                    label_keys.insert(k.as_str());
                }
            }
            for g in &w.gangs {
                for (k, _) in &g.required_topology {
                    topology_keys.insert(k.as_str());
                }
            }
        }
        Self {
            label_keys,
            topology_keys,
            need_runtimes,
            need_chip_sharing,
            has_workloads: !workloads.is_empty(),
        }
    }
}

fn extract_filtered_str_pairs(
    obj: &Bound<'_, PyAny>,
    wanted_keys: &FxHashSet<&str>,
) -> PyResult<Vec<(String, String)>> {
    if wanted_keys.is_empty() {
        return Ok(Vec::new());
    }
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        if tuple.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(wanted_keys.len().min(tuple.len()));
        for entry in tuple.iter() {
            let pair = entry.cast::<PyTuple>()?;
            let k_any = pair.get_item(0)?;
            let k_str = k_any.cast::<PyString>()?.to_str()?;
            if wanted_keys.contains(k_str) {
                let v_any = pair.get_item(1)?;
                let v_str = v_any.cast::<PyString>()?.to_str()?;
                out.push((k_str.to_owned(), v_str.to_owned()));
            }
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for entry in PyIterator::from_object(obj)? {
        let entry = entry?;
        let (k, v): (String, String) = entry.extract()?;
        if wanted_keys.contains(k.as_str()) {
            out.push((k, v));
        }
    }
    Ok(out)
}

fn extract_cell(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    filter: &CellExtractFilter<'_>,
) -> PyResult<CapacityCell> {
    let cell_id: String = obj
        .getattr(intern!(py, "cell_id"))?
        .cast::<PyString>()?
        .to_str()?
        .to_owned();
    let capacity = extract_resource_vector(py, &obj.getattr(intern!(py, "capacity"))?)?;
    let enabled: bool = obj.getattr(intern!(py, "enabled"))?.extract()?;

    if !filter.has_workloads {
        return Ok(CapacityCell {
            cell_id,
            capacity,
            capacity_class: CapacityClass::OnDemand,
            labels: Vec::new(),
            topology: Vec::new(),
            runtimes: FxHashSet::default(),
            unit_prices: ResourceVector::default(),
            route_priority: 0,
            startup_latency_seconds: 0,
            max_replica_resources: None,
            max_gang_replicas: None,
            exclusive_workloads: false,
            autoscale_request_workload_id: None,
            enabled,
            worker_count: 1,
            chip_sharing: false,
            chips_per_host: None,
        });
    }

    let cls_str = extract_str_enum(&obj.getattr(intern!(py, "capacity_class"))?)?;
    let capacity_class = CapacityClass::parse(&cls_str).map_err(to_py_value_err)?;
    let labels =
        extract_filtered_str_pairs(&obj.getattr(intern!(py, "labels"))?, &filter.label_keys)?;
    let topology = extract_filtered_str_pairs(
        &obj.getattr(intern!(py, "topology"))?,
        &filter.topology_keys,
    )?;

    let mut runtimes = FxHashSet::default();
    if filter.need_runtimes {
        let rt_obj = obj.getattr(intern!(py, "runtimes"))?;
        if let Ok(fs) = rt_obj.cast::<PyFrozenSet>() {
            runtimes.reserve(fs.len());
            for rt in fs.iter() {
                runtimes.insert(rt.cast::<PyString>()?.to_str()?.to_owned());
            }
        } else {
            for rt in PyIterator::from_object(&rt_obj)? {
                runtimes.insert(rt?.extract::<String>()?);
            }
        }
    }

    let unit_prices = extract_resource_vector(py, &obj.getattr(intern!(py, "unit_prices"))?)?;
    let route_priority: i64 = obj.getattr(intern!(py, "route_priority"))?.extract()?;
    let startup_latency_seconds: i64 = obj
        .getattr(intern!(py, "startup_latency_seconds"))?
        .extract()?;

    let max_rep_obj = obj.getattr(intern!(py, "max_replica_resources"))?;
    let max_replica_resources = if max_rep_obj.is_none() {
        None
    } else {
        Some(extract_resource_vector(py, &max_rep_obj)?)
    };

    let max_gang_replicas: Option<i64> =
        obj.getattr(intern!(py, "max_gang_replicas"))?.extract()?;
    let exclusive_workloads: bool = obj.getattr(intern!(py, "exclusive_workloads"))?.extract()?;
    let autoscale_request_workload_id: Option<String> = obj
        .getattr(intern!(py, "autoscale_request_workload_id"))?
        .extract()?;
    let worker_count: usize = obj.getattr(intern!(py, "worker_count"))?.extract()?;
    let (chip_sharing, chips_per_host) = if filter.need_chip_sharing {
        (
            obj.getattr(intern!(py, "chip_sharing"))?.extract()?,
            obj.getattr(intern!(py, "chips_per_host"))?.extract()?,
        )
    } else {
        (false, None)
    };

    Ok(CapacityCell {
        cell_id,
        capacity,
        capacity_class,
        labels,
        topology,
        runtimes,
        unit_prices,
        route_priority,
        startup_latency_seconds,
        max_replica_resources,
        max_gang_replicas,
        exclusive_workloads,
        autoscale_request_workload_id,
        enabled,
        worker_count,
        chip_sharing,
        chips_per_host,
    })
}

fn extract_lease(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<CapacityLease> {
    let priority_i32: i32 = obj.getattr(intern!(py, "priority"))?.extract()?;
    Ok(CapacityLease {
        lease_id: obj.getattr(intern!(py, "lease_id"))?.extract()?,
        workload_id: obj.getattr(intern!(py, "workload_id"))?.extract()?,
        attempt: obj.getattr(intern!(py, "attempt"))?.extract()?,
        identity: extract_identity(py, &obj.getattr(intern!(py, "identity"))?)?,
        cell_id: obj.getattr(intern!(py, "cell_id"))?.extract()?,
        resources: extract_resource_vector(py, &obj.getattr(intern!(py, "resources"))?)?,
        priority: PriorityBand::from_i32(priority_i32).map_err(to_py_value_err)?,
        hourly_cost: extract_dec(&obj.getattr(intern!(py, "hourly_cost"))?)?,
        reserved_cost: extract_dec(&obj.getattr(intern!(py, "reserved_cost"))?)?,
        resource_hours_reserved: extract_resource_vector(
            py,
            &obj.getattr(intern!(py, "resource_hours_reserved"))?,
        )?,
        checkpoint_policy: extract_checkpoint_policy(
            py,
            &obj.getattr(intern!(py, "checkpoint_policy"))?,
        )?,
        revocable: obj.getattr(intern!(py, "revocable"))?.extract()?,
        fencing_epoch: obj.getattr(intern!(py, "fencing_epoch"))?.extract()?,
        tpu_chips: obj.getattr(intern!(py, "tpu_chips"))?.extract()?,
    })
}

fn extract_quota(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Quota> {
    Ok(Quota {
        scope: extract_scope(py, &obj.getattr(intern!(py, "scope"))?)?,
        limit: extract_resource_vector(py, &obj.getattr(intern!(py, "limit"))?)?,
        weight: extract_dec(&obj.getattr(intern!(py, "weight"))?)?,
    })
}

fn extract_budget(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Budget> {
    Ok(Budget {
        scope: extract_scope(py, &obj.getattr(intern!(py, "scope"))?)?,
        limit: extract_dec(&obj.getattr(intern!(py, "limit"))?)?,
        spent: extract_dec(&obj.getattr(intern!(py, "spent"))?)?,
        currency: obj.getattr(intern!(py, "currency"))?.extract()?,
        accelerator_hour_limits: extract_resource_vector(
            py,
            &obj.getattr(intern!(py, "accelerator_hour_limits"))?,
        )?,
        accelerator_hours_spent: extract_resource_vector(
            py,
            &obj.getattr(intern!(py, "accelerator_hours_spent"))?,
        )?,
        hard_limit: obj.getattr(intern!(py, "hard_limit"))?.extract()?,
    })
}

fn rv_to_py(rv: &ResourceVector) -> Vec<(String, String)> {
    rv.items
        .iter()
        .map(|(k, v)| (k.clone(), v.to_sci_string()))
        .collect()
}

fn lease_to_py<'py>(py: Python<'py>, l: &CapacityLease) -> PyResult<Bound<'py, PyTuple>> {
    let identity = (
        l.identity.tenant_id.as_str(),
        l.identity.project_id.as_str(),
        l.identity.principal_id.as_str(),
    );
    let cp = (
        l.checkpoint_policy.mode.as_str(),
        l.checkpoint_policy.grace_period_seconds,
        l.checkpoint_policy.checkpoint_interval_seconds,
        l.checkpoint_policy.allow_forced_termination,
    );
    let chips = PyTuple::new(py, &l.tpu_chips)?;
    let elements: [Py<PyAny>; 14] = [
        l.lease_id.clone().into_pyobject(py)?.into_any().unbind(),
        l.workload_id.clone().into_pyobject(py)?.into_any().unbind(),
        l.attempt.into_pyobject(py)?.into_any().unbind(),
        identity.into_pyobject(py)?.into_any().unbind(),
        l.cell_id.clone().into_pyobject(py)?.into_any().unbind(),
        rv_to_py(&l.resources)
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        l.priority.as_i32().into_pyobject(py)?.into_any().unbind(),
        l.hourly_cost
            .to_sci_string()
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        l.reserved_cost
            .to_sci_string()
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        rv_to_py(&l.resource_hours_reserved)
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        cp.into_pyobject(py)?.into_any().unbind(),
        l.revocable
            .into_pyobject(py)?
            .to_owned()
            .into_any()
            .unbind(),
        l.fencing_epoch.into_pyobject(py)?.into_any().unbind(),
        chips.into_any().unbind(),
    ];
    PyTuple::new(py, elements)
}

fn score_to_py<'py>(py: Python<'py>, s: &PlacementScore) -> PyResult<Bound<'py, PyTuple>> {
    let elements: [Py<PyAny>; 9] = [
        s.preferred_cell_rank.into_pyobject(py)?.into_any().unbind(),
        s.preferred_label_misses
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        s.route_priority.into_pyobject(py)?.into_any().unbind(),
        s.capacity_class_rank.into_pyobject(py)?.into_any().unbind(),
        s.startup_latency_seconds
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        s.cost_unknown
            .into_pyobject(py)?
            .to_owned()
            .into_any()
            .unbind(),
        s.estimated_cost
            .to_sci_string()
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        s.fractional_waste
            .to_sci_string()
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        s.cell_id.clone().into_pyobject(py)?.into_any().unbind(),
    ];
    PyTuple::new(py, elements)
}

fn placement_to_py<'py>(py: Python<'py>, p: &PlacementDecision) -> PyResult<Bound<'py, PyTuple>> {
    let members = PyList::empty(py);
    for m in &p.member_leases {
        members.append(lease_to_py(py, m)?)?;
    }
    let elements: [Py<PyAny>; 4] = [
        p.workload_id.clone().into_pyobject(py)?.into_any().unbind(),
        lease_to_py(py, &p.lease)?.into_any().unbind(),
        score_to_py(py, &p.score)?.into_any().unbind(),
        members.into_any().unbind(),
    ];
    PyTuple::new(py, elements)
}

fn victim_to_py<'py>(py: Python<'py>, v: &PreemptionVictim) -> PyResult<Bound<'py, PyTuple>> {
    let elements: [Py<PyAny>; 4] = [
        v.lease_id.clone().into_pyobject(py)?.into_any().unbind(),
        v.workload_id.clone().into_pyobject(py)?.into_any().unbind(),
        v.action.as_str().into_pyobject(py)?.into_any().unbind(),
        v.grace_period_seconds
            .into_pyobject(py)?
            .into_any()
            .unbind(),
    ];
    PyTuple::new(py, elements)
}

fn preemption_to_py<'py>(py: Python<'py>, p: &PreemptionPlan) -> PyResult<Bound<'py, PyTuple>> {
    let victims = PyList::empty(py);
    for v in &p.victims {
        victims.append(victim_to_py(py, v)?)?;
    }
    let elements: [Py<PyAny>; 5] = [
        p.workload_id.clone().into_pyobject(py)?.into_any().unbind(),
        p.cell_id.clone().into_pyobject(py)?.into_any().unbind(),
        victims.into_any().unbind(),
        lease_to_py(py, &p.replacement_lease)?.into_any().unbind(),
        score_to_py(py, &p.score)?.into_any().unbind(),
    ];
    PyTuple::new(py, elements)
}

fn cell_infeasibility_to_py<'py>(
    py: Python<'py>,
    c: &CellInfeasibility,
) -> PyResult<Bound<'py, PyTuple>> {
    let elements: [Py<PyAny>; 3] = [
        c.cell_id.clone().into_pyobject(py)?.into_any().unbind(),
        c.code.as_str().into_pyobject(py)?.into_any().unbind(),
        c.message.clone().into_pyobject(py)?.into_any().unbind(),
    ];
    PyTuple::new(py, elements)
}

fn infeasibility_to_py<'py>(py: Python<'py>, i: &Infeasibility) -> PyResult<Bound<'py, PyTuple>> {
    let cells = PyList::empty(py);
    for c in &i.cells {
        cells.append(cell_infeasibility_to_py(py, c)?)?;
    }
    let elements: [Py<PyAny>; 4] = [
        i.workload_id.clone().into_pyobject(py)?.into_any().unbind(),
        i.code.as_str().into_pyobject(py)?.into_any().unbind(),
        i.message.clone().into_pyobject(py)?.into_any().unbind(),
        cells.into_any().unbind(),
    ];
    PyTuple::new(py, elements)
}

fn result_to_py<'py>(py: Python<'py>, r: SchedulingResult) -> PyResult<Bound<'py, PyTuple>> {
    let placements = PyList::empty(py);
    for p in &r.placements {
        placements.append(placement_to_py(py, p)?)?;
    }
    let preemptions = PyList::empty(py);
    for p in &r.preemptions {
        preemptions.append(preemption_to_py(py, p)?)?;
    }
    let infeasibilities = PyList::empty(py);
    for i in &r.infeasibilities {
        infeasibilities.append(infeasibility_to_py(py, i)?)?;
    }
    let considered = PyList::new(py, &r.considered_order)?;
    let elements: [Py<PyAny>; 4] = [
        placements.into_any().unbind(),
        preemptions.into_any().unbind(),
        infeasibilities.into_any().unbind(),
        considered.into_any().unbind(),
    ];
    PyTuple::new(py, elements)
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
    for item in PyIterator::from_object(free)? {
        free_set.insert(item?.extract::<i64>()?);
    }
    let chosen = py.detach(|| {
        tpu_chips::pick_chips(
            &free_set,
            count,
            indexes.as_deref(),
            total_chips,
            chips_per_host,
        )
    });
    match chosen {
        Some(chips) => Ok(Some(PyTuple::new(py, chips)?)),
        None => Ok(None),
    }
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
    let scheduler = Scheduler::new(currency, prec).map_err(to_py_value_err)?;

    let mut rust_workloads = Vec::with_capacity(workloads.len().unwrap_or(0));
    for item in PyIterator::from_object(workloads)? {
        rust_workloads.push(extract_workload(py, &item?)?);
    }

    let filter = CellExtractFilter::from_workloads(&rust_workloads);
    let mut rust_cells = Vec::with_capacity(cells.len().unwrap_or(0));
    for item in PyIterator::from_object(cells)? {
        rust_cells.push(extract_cell(py, &item?, &filter)?);
    }

    let mut rust_leases = Vec::new();
    if let Some(leases_obj) = leases {
        for item in PyIterator::from_object(leases_obj)? {
            rust_leases.push(extract_lease(py, &item?)?);
        }
    }

    let mut rust_quotas = Vec::new();
    if let Some(quotas_obj) = quotas {
        for item in PyIterator::from_object(quotas_obj)? {
            rust_quotas.push(extract_quota(py, &item?)?);
        }
    }

    let mut rust_budgets = Vec::new();
    if let Some(budgets_obj) = budgets {
        for item in PyIterator::from_object(budgets_obj)? {
            rust_budgets.push(extract_budget(py, &item?)?);
        }
    }

    // Release the GIL while executing the pure-Rust scheduler decision engine.
    let result = py
        .detach(|| {
            scheduler.schedule(
                rust_workloads,
                rust_cells,
                rust_leases,
                rust_quotas,
                rust_budgets,
            )
        })
        .map_err(to_py_value_err)?;

    result_to_py(py, result)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(allowed_chip_counts, m)?)?;
    m.add_function(wrap_pyfunction!(chip_request_error, m)?)?;
    m.add_function(wrap_pyfunction!(pick_chips, m)?)?;
    m.add_function(wrap_pyfunction!(schedule_snapshot, m)?)?;
    Ok(())
}
