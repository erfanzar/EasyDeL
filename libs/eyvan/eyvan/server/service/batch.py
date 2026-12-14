# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Batch fan-out expansion over ordinary durable workloads."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

from pydantic import ValidationError

from eyvan.records import WorkloadDefinition

DEFAULT_MAX_FAN_OUT = 1000
BATCH_INDEX_ENV = "EYVAN_BATCH_INDEX"
BATCH_COUNT_ENV = "EYVAN_BATCH_COUNT"


class BatchError(ValueError):
    """Raised when a batch request cannot be expanded into valid workloads."""


@dataclass(frozen=True, slots=True)
class BatchRequest:
    """One fan-out request: a template plus the number of tasks to create."""

    template: WorkloadDefinition
    count: int
    name_prefix: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.count, int) or isinstance(self.count, bool) or self.count < 1:
            raise BatchError("batch count must be a positive integer")


def expand(request: BatchRequest, *, max_fan_out: int = DEFAULT_MAX_FAN_OUT) -> list[WorkloadDefinition]:
    """Expand one batch request into validated per-task workload definitions."""

    if request.count > max_fan_out:
        raise BatchError(
            f"batch of {request.count} exceeds the {max_fan_out}-task fan-out limit; "
            "split the work or raise the limit deliberately"
        )
    reserved = {BATCH_INDEX_ENV, BATCH_COUNT_ENV} & set(request.template.environment)
    if reserved:
        raise BatchError(f"batch template must not set reserved variables: {', '.join(sorted(reserved))}")

    prefix = request.name_prefix or request.template.name
    base_dump = request.template.model_dump()
    tasks: list[WorkloadDefinition] = []
    for index in range(request.count):
        payload = {
            **base_dump,
            "name": f"{prefix}-{index}",
            "environment": {
                **request.template.environment,
                BATCH_INDEX_ENV: str(index),
                BATCH_COUNT_ENV: str(request.count),
            },
        }
        try:
            tasks.append(WorkloadDefinition.model_validate(payload))
        except ValidationError as exc:
            raise BatchError(f"batch task {index} is not a valid workload: {exc}") from exc
    return tasks


def task_index(workload_environment: tp.Mapping[str, str]) -> int:
    """Return a task's batch index, or -1 if absent/invalid."""

    raw = workload_environment.get(BATCH_INDEX_ENV)
    if raw is None:
        return -1
    try:
        return int(raw)
    except ValueError:
        return -1


def child_idempotency_key(parent_key: str, index: int) -> str:
    """Derive a stable per-child idempotency key from the parent request key."""

    return f"{parent_key}:task:{index}"


__all__ = (
    "BATCH_COUNT_ENV",
    "BATCH_INDEX_ENV",
    "DEFAULT_MAX_FAN_OUT",
    "BatchError",
    "BatchRequest",
    "child_idempotency_key",
    "expand",
    "task_index",
)
