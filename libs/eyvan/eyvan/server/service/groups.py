# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Validation and member naming for heterogeneous workload groups."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

from eyvan.records import WorkloadDefinition
from eyvan.server.service.batch import DEFAULT_MAX_FAN_OUT
from eyvan.server.service.errors import InputError

MAX_GROUP_MEMBERS = DEFAULT_MAX_FAN_OUT


class GroupError(InputError, ValueError):
    """Raised when a heterogeneous group request is not well formed."""


@dataclass(frozen=True, slots=True)
class GroupRole:
    """One named shape within a heterogeneous group and its replica count."""

    name: str
    template: WorkloadDefinition
    count: int = 1


def validate(roles: tp.Sequence[GroupRole], *, max_members: int = MAX_GROUP_MEMBERS) -> int:
    """Validate a group request and return its total member count."""

    if not roles:
        raise GroupError("a group must declare at least one role")
    names = [r.name for r in roles]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise GroupError(f"group role names must be unique; repeated: {', '.join(duplicates)}")
    for role in roles:
        if not role.name.strip():
            raise GroupError("group role names must not be blank")
        if role.count < 1:
            raise GroupError(f"group role {role.name!r} must declare a positive count")
    members = sum(r.count for r in roles)
    if members > max_members:
        raise GroupError(
            f"group of {members} members exceeds the {max_members}-member limit; "
            "split the run or raise the limit deliberately"
        )
    if len(roles) == 1:
        raise GroupError(
            f"group declares only the role {roles[0].name!r}; a single-shape run is a batch, "
            "which admits its tasks independently and costs nothing to gate"
        )
    return members


def member_names(roles: tp.Sequence[GroupRole], *, prefix: str = "") -> tuple[str, ...]:
    """Return deterministic member names in declaration order."""

    stem = prefix or "group"
    return tuple(f"{stem}-{role.name}-{idx}" for role in roles for idx in range(role.count))


__all__ = ("MAX_GROUP_MEMBERS", "GroupError", "GroupRole", "member_names", "validate")
