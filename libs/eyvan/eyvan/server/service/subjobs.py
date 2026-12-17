# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Bounded, cycle-safe traversal and scope validation for parent/child workload trees."""

from __future__ import annotations

import typing as tp
from collections import deque

from eyvan.records import WorkloadRecord
from eyvan.server.service.errors import ConflictError, InputError

MAX_JOB_TREE_DEPTH = 32
MAX_LIVE_CHILDREN = 256


class ChildLoader(tp.Protocol):
    """Load the direct children of one workload."""

    async def __call__(self, parent_workload_id: str) -> list[WorkloadRecord]: ...


class JobTreeError(InputError):
    """A named parent/child relation is not a valid tree."""


class JobTreeTooDeepError(ConflictError):
    """The durable tree exceeds the cascade depth limit or contains a cycle."""


class JobTreeTooWideError(ConflictError):
    """A parent already holds the maximum allowed number of live children."""


async def parent_depth(
    workload_id: str,
    load_parent: tp.Callable[[str], tp.Awaitable[WorkloadRecord | None]],
    *,
    max_depth: int = MAX_JOB_TREE_DEPTH,
) -> int:
    """Walk upward from ``workload_id``, refusing cycles and chains deeper than ``max_depth``."""

    depth = 0
    seen: set[str] = {workload_id}
    current = workload_id
    while (parent := await load_parent(current)) is not None:
        if parent.id in seen:
            raise JobTreeTooDeepError(f"job tree above {workload_id!r} contains a cycle at {parent.id!r}")
        depth += 1
        if depth >= max_depth:
            raise JobTreeTooDeepError(
                f"job tree above {workload_id!r} is deeper than {max_depth} levels; "
                "a self-submitting callable will not stop on its own"
            )
        seen.add(parent.id)
        current = parent.id
    return depth


async def collect_descendants(
    root_id: str,
    load_children: ChildLoader,
    *,
    max_depth: int = MAX_JOB_TREE_DEPTH,
) -> list[WorkloadRecord]:
    """Return all descendants of ``root_id`` in BFS (parent-before-child) order."""

    visited: set[str] = {root_id}
    ordered: list[WorkloadRecord] = []
    frontier = deque([(root_id, 0)])
    while frontier:
        parent_id, depth = frontier.popleft()
        if depth >= max_depth:
            raise JobTreeTooDeepError(
                f"job tree below {root_id!r} is deeper than {max_depth} levels; refusing to walk further. "
                "Cancel individual subtrees, or cancel this workload alone with cascade=false."
            )
        for child in await load_children(parent_id):
            if child.id not in visited:
                visited.add(child.id)
                ordered.append(child)
                frontier.append((child.id, depth + 1))
    return ordered


def validate_parent(child_scope: tuple[str, str], parent: WorkloadRecord) -> None:
    """Ensure a child workload belongs to the same org and project as its parent."""

    org_id, project_id = child_scope
    if parent.org_id != org_id or parent.project_id != project_id:
        raise JobTreeError(
            f"parent workload {parent.id!r} belongs to {parent.org_id}/{parent.project_id}, "
            f"not the child's {org_id}/{project_id}"
        )


__all__ = (
    "MAX_JOB_TREE_DEPTH",
    "MAX_LIVE_CHILDREN",
    "ChildLoader",
    "JobTreeError",
    "JobTreeTooDeepError",
    "JobTreeTooWideError",
    "collect_descendants",
    "parent_depth",
    "validate_parent",
)
