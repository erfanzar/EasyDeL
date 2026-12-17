# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Validation and deterministic topological ordering for small workload DAGs."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

from eyvan.records import WorkloadDefinition
from eyvan.server.service.batch import DEFAULT_MAX_FAN_OUT
from eyvan.server.service.errors import InputError

MAX_DAG_DEPTH = 32


class DagError(InputError, ValueError):
    """Raised when a DAG request is not a valid directed acyclic graph."""


@dataclass(frozen=True, slots=True)
class DagNode:
    """One named stage and the sibling stages it depends on."""

    name: str
    template: WorkloadDefinition
    depends_on: tuple[str, ...] = ()


def validate(nodes: tp.Sequence[DagNode], *, max_fan_out: int = DEFAULT_MAX_FAN_OUT) -> tuple[str, ...]:
    """Validate a DAG request and return its node names in deterministic topological order."""

    if not nodes:
        raise DagError("a DAG must declare at least one node")
    if len(nodes) > max_fan_out:
        raise DagError(
            f"DAG of {len(nodes)} nodes exceeds the {max_fan_out}-node limit; "
            "split the pipeline or raise the limit deliberately"
        )
    names = [node.name for node in nodes]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise DagError(f"DAG node names must be unique; repeated: {', '.join(duplicates)}")

    known = set(names)
    for node in nodes:
        if node.name in node.depends_on:
            raise DagError(f"DAG node {node.name!r} cannot depend on itself")
        unknown = sorted(set(node.depends_on) - known)
        if unknown:
            raise DagError(
                f"DAG node {node.name!r} depends on {unknown[0]!r}, which is not a node in this request; "
                "dependencies must name a sibling node"
            )
        if len(set(node.depends_on)) != len(node.depends_on):
            raise DagError(f"DAG node {node.name!r} repeats a dependency")

    remaining = {node.name: set(node.depends_on) for node in nodes}
    order: list[str] = []
    while remaining:
        ready = [name for name in names if name in remaining and not remaining[name]]
        if not ready:
            raise DagError(f"DAG contains a cycle among: {', '.join(sorted(remaining))}")
        for name in ready:
            del remaining[name]
            order.append(name)
        for pending in remaining.values():
            pending.difference_update(ready)

    by_name = {node.name: node for node in nodes}
    depths: dict[str, int] = {}
    for name in order:
        depths[name] = 1 + max((depths[p] for p in by_name[name].depends_on), default=0)
    depth = max(depths.values(), default=0)
    if depth > MAX_DAG_DEPTH:
        raise DagError(f"DAG chain is {depth} nodes deep, above the {MAX_DAG_DEPTH}-node limit")
    return tuple(order)


__all__ = ("MAX_DAG_DEPTH", "DagError", "DagNode", "validate")
