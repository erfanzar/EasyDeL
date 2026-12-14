# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Explicit project trust policy for serialized Python callables."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass

from eyvan.server.service.errors import AuthorizationError


@dataclass(frozen=True, slots=True)
class CallableProjectTrustPolicy:
    """Authorize callable deserialization for explicitly selected projects."""

    trusted_projects: frozenset[str] = frozenset()
    trust_all: bool = False

    @classmethod
    def from_projects(cls, projects: tp.Collection[str]) -> CallableProjectTrustPolicy:
        normalized = frozenset(projects)
        return cls(trusted_projects=normalized, trust_all="*" in normalized)

    @classmethod
    def allow_all(cls) -> CallableProjectTrustPolicy:
        return cls(trust_all=True)

    def allows(self, org_id: str, project_id: str) -> bool:
        if self.trust_all:
            return True
        return bool(self.trusted_projects & {"*", f"{org_id}/*", project_id, f"{org_id}/{project_id}"})

    def require(self, org_id: str, project_id: str) -> None:
        if self.allows(org_id, project_id):
            return
        cmd = f"`eyvan project create {project_id} --org {org_id} --owner <owner> --trust-callables`"
        if self.trusted_projects:
            remedy = f"this plane trusts {', '.join(sorted(self.trusted_projects))}; grant trust dynamically with {cmd}"
        else:
            remedy = (
                f"this plane trusts no project for callables; trust this project dynamically with {cmd}, "
                "set EYVAN_TRUSTED_CALLABLE_PROJECTS, or run it as a loopback development plane"
            )
        raise AuthorizationError(
            f"callable workloads are not trusted for project {org_id}/{project_id}; {remedy}. "
            "Submissions take their org and project from the active Eyvan context, which "
            "'eyvan context' will show and 'eyvan use' will change"
        )


__all__ = ("CallableProjectTrustPolicy",)
