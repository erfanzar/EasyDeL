# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Time-limited team admission exceptions. No account, policy or workload edits."""

from __future__ import annotations

import secrets
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from eyvan import records as rec
from eyvan.server.service._control_plane import shared as s
from eyvan.server.service.deployment_review import live_principal
from eyvan.server.service.local_limits import LocalAllowance

_MAX_WINDOW = timedelta(days=7)
_MAX_TPU = 1_000_000


class LocalGrantSpec(BaseModel):
    """One exact beneficiary and target; the plane supplies issuer, ID and revision."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    subject: str = Field(pattern=rec.TEAM_SUBJECT_PATTERN)
    org_id: str = Field(min_length=1, max_length=128)
    project_id: str = Field(min_length=1, max_length=128)
    fleet: str = Field(min_length=1, max_length=96)
    shape: str = Field(min_length=1, max_length=128)
    reason: str = Field(min_length=1, max_length=256)
    starts_at: AwareDatetime
    expires_at: AwareDatetime
    tpu_quota_delta: int = Field(default=0, ge=0, le=_MAX_TPU, strict=True)
    priority_ceiling: int | None = Field(default=None, ge=0, le=1000, strict=True)

    @field_validator("starts_at", "expires_at", mode="before")
    @classmethod
    def _timestamp(cls, value: object) -> datetime:
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            return datetime.fromisoformat(value)
        raise ValueError("An ISO 8601 timestamp with timezone is required")

    @field_validator("starts_at", "expires_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        try:
            return value.astimezone(UTC)
        except OverflowError as exc:
            raise ValueError("Timestamp is outside the UTC range") from exc

    @model_validator(mode="after")
    def _validate_window(self) -> Self:
        if not timedelta(0) < self.expires_at - self.starts_at <= _MAX_WINDOW:
            raise ValueError("Grant duration must be positive and at most seven days")
        if not self.tpu_quota_delta and self.priority_ceiling is None:
            raise ValueError("Specify a TPU quota increase or a priority ceiling")
        return self


def _allowed_pool(pool: rec.CapacityPoolRecord, spec: LocalGrantSpec, policy: rec.PolicyRecord | None) -> bool:
    if not (
        pool.enabled
        and pool.max_cells > 0
        and pool.owner_org_id in (None, spec.org_id)
        and pool.fleet_name == spec.fleet
        and pool.accelerator_type == spec.shape
        and (not spec.tpu_quota_delta or pool.allocatable.tpu > 0)
    ):
        return False
    return policy is None or (
        spec.shape not in policy.denied_accelerator_types
        and (not policy.allowed_regions or pool.region in policy.allowed_regions)
        and (not policy.allowed_providers or pool.provider in policy.allowed_providers)
        and (not policy.allowed_capacity_classes or pool.capacity_class.value in policy.allowed_capacity_classes)
    )


def _limits(
    cap: int | None, priority: int, grants: Sequence[rec.LocalGrantRecord | LocalGrantSpec]
) -> dict[str, int | None]:
    allowance = LocalAllowance(
        delta=max((grant.tpu_quota_delta for grant in grants), default=0),
        priority=max((grant.priority_ceiling or 0 for grant in grants), default=0),
    )
    return {
        "max_tpu_units": allowance.tpu_cap(cap),
        "priority_ceiling": allowance.priority_cap(priority),
    }


async def _grant_scope_enabled(tx: s.RepositorySession, spec: LocalGrantSpec) -> bool:
    # Match admission's scope -> cap lock order. Apply vetoes only on a new issue, not on replay.
    org = await tx.get_organization(spec.org_id)
    project = await tx.get_project(spec.org_id, spec.project_id)
    return (org is None or (org.enabled and project is not None)) and (project is None or project.enabled)


class LocalGrantsMixin:
    """Interactive authentication belongs to the route; transaction checks never mint permissions."""

    repository: s.Repository
    authorizer: s.Authorizer
    governance_enabled: bool

    def _require_grant_access(self, principal: rec.Principal, *, own_list: bool = False) -> None:
        if not self.governance_enabled or principal.subject == "eyvan-bootstrap":
            raise s.AuthorizationError("Local grants require a human team identity")
        if not own_list:
            self.authorizer.require(principal, rec.Permission.MANAGE_FLEET)

    async def list_local_grants(self, principal: rec.Principal, *, subject: str) -> list[rec.LocalGrantRecord]:
        self._require_grant_access(principal, own_list=principal.subject == subject)
        if not subject or not subject.strip():
            raise s.InputError("A grant subject is required")
        async with s.read_view(self.repository) as tx:
            if (user := await tx.get_user(principal.subject)) is not None and user.disabled:
                raise s.AuthorizationError("Account disabled")
            return await tx.list_local_grants(subject=subject)

    async def _grant_target(
        self, tx: s.RepositorySession, principal: rec.Principal, spec: LocalGrantSpec, now: datetime, scope_enabled: bool
    ) -> tuple[rec.UserRecord, rec.PolicyRecord | None, list[str]]:
        if principal.subject == spec.subject:
            raise s.AuthorizationError("Administrators may not issue grants to themselves")
        if spec.expires_at <= now or spec.starts_at > now + _MAX_WINDOW:
            raise s.InputError("Grant must be unexpired and start within seven days")
        user = s.require_record(await tx.get_user(spec.subject), "user", spec.subject)
        if user.disabled:
            raise s.AuthorizationError("Grant beneficiary disabled")
        roles = await tx.list_role_grants(subject=spec.subject)
        start = max(spec.starts_at, now)
        beneficiary = rec.Principal(subject=spec.subject, grants=tuple(r.grant for r in roles if r.active_at(start)))
        self.authorizer.require(beneficiary, rec.Permission.SUBMIT, org_id=spec.org_id, project_id=spec.project_id)
        if spec.tpu_quota_delta:
            if type(user.max_tpu_units) is not int:
                raise s.ConflictError("TPU quota increases require a finite account max_tpu_units")
            if user.max_tpu_units + spec.tpu_quota_delta > _MAX_TPU:
                raise s.InputError("Grant would exceed the 1,000,000 TPU unit limit")
        # Inspect the policy without taking a policy-row lock under the account cap lock.
        policies = await tx.list_policies(org_id=spec.org_id)
        policy = next((p for p in policies if p.project_id == spec.project_id), None)
        vetoes = []
        if not scope_enabled:
            vetoes.append("Organization or project disabled or project not registered")
        if user.allowed_fleets is not None and spec.fleet not in user.allowed_fleets:
            vetoes.append("Fleet is not allowed for this account")
        pools = await tx.list_capacity_pools(fleet_name=spec.fleet)
        if not any(_allowed_pool(pool, spec, policy) for pool in pools):
            vetoes.append("No enabled pool matches this fleet and shape under project policy")
        return user, policy, vetoes

    async def preview_local_grant(self, principal: rec.Principal, spec: LocalGrantSpec) -> dict[str, object]:
        """Project the first usable instant and expiry, not a reservation or a promise of admission."""
        self._require_grant_access(principal)
        async with s.read_view(self.repository) as tx:
            scope_enabled = await _grant_scope_enabled(tx, spec)
            if (actor := await tx.get_user(principal.subject)) is not None and actor.disabled:
                raise s.AuthorizationError("Account disabled")
            now = s.utcnow()
            user, policy, vetoes = await self._grant_target(tx, principal, spec, now, scope_enabled)
            grants = await tx.list_local_grants(subject=spec.subject, org_id=spec.org_id, project_id=spec.project_id)
            scoped = [g for g in grants if g.fleet == spec.fleet and g.shape == spec.shape]
            start = max(now, spec.starts_at)
            active = [g for g in scoped if g.active_at(start)]
            remaining = [g for g in scoped if g.active_at(spec.expires_at)]
            cap, priority = user.max_tpu_units, policy.max_priority if policy else 1000
            quota_caps = {}
            for scope, project, subject in (
                ("org", None, None),
                ("project", spec.project_id, None),
                ("principal", spec.project_id, spec.subject),
            ):
                quota = await tx.get_quota(spec.org_id, project, subject)
                if quota is not None and "tpu" in quota.constrained_resources:
                    quota_caps[scope] = quota.limits.tpu
            return {
                **spec.model_dump(mode="json", exclude={"reason"}),
                "effective_at": start.isoformat(),
                "baseline": _limits(cap, priority, []),
                "before": _limits(cap, priority, active),
                "effective": _limits(cap, priority, [*active, spec]),
                "at_expiry": _limits(cap, priority, remaining),
                "stacking": "maximum quota delta and maximum priority ceiling, never added together",
                "policy": {
                    "max_priority": priority,
                    "allowed_fleets": None if user.allowed_fleets is None else list(user.allowed_fleets),
                    "allowed_providers": list(policy.allowed_providers) if policy else [],
                    "allowed_regions": list(policy.allowed_regions) if policy else [],
                    "allowed_capacity_classes": list(policy.allowed_capacity_classes) if policy else [],
                    "denied_accelerator_types": list(policy.denied_accelerator_types) if policy else [],
                    "tpu_quota_limits": quota_caps,
                    "approval_tpu_threshold": user.approval_tpu_threshold,
                    "guaranteed_tpu_units": user.guaranteed_tpu_units,
                    "can_borrow": user.can_borrow,
                },
                "vetoes": vetoes,
                "unchanged_checks": ["submit", "fleet and shape", "approval", "borrowing", "quotas", "budget"],
                "interrupts_running_jobs": False,
            }

    async def issue_local_grant(
        self,
        principal: rec.Principal,
        spec: LocalGrantSpec,
        *,
        expected_subject: str,
        credential_grants: Sequence[rec.RoleGrant],
        idempotency_key: str,
    ) -> tuple[rec.LocalGrantRecord, bool]:
        return await self._change_local_grant(principal, spec, expected_subject, credential_grants, idempotency_key)

    async def revoke_local_grant(
        self,
        principal: rec.Principal,
        grant_id: str,
        *,
        expected_subject: str,
        credential_grants: Sequence[rec.RoleGrant],
        idempotency_key: str,
        expected_revision: int,
    ) -> tuple[rec.LocalGrantRecord, bool]:
        if type(expected_revision) is not int or expected_revision < 1:
            raise s.InputError("A positive expected_revision is required")
        return await self._change_local_grant(
            principal, (grant_id, expected_revision), expected_subject, credential_grants, idempotency_key
        )

    async def _change_local_grant(
        self,
        principal: rec.Principal,
        change: LocalGrantSpec | tuple[str, int],
        expected_subject: str,
        credential_grants: Sequence[rec.RoleGrant],
        idempotency_key: str,
    ) -> tuple[rec.LocalGrantRecord, bool]:
        self._require_grant_access(principal)
        if expected_subject != principal.subject:
            raise s.AuthorizationError("Authenticated subject does not match expected_subject")
        operation = "local_grant.issue" if isinstance(change, LocalGrantSpec) else "local_grant.revoke"
        scope = s.storage_scope("local_grant", principal.subject)
        key = s._validate_idempotency_key(idempotency_key)
        fingerprint = s._fingerprint(
            change if isinstance(change, LocalGrantSpec) else {"grant_id": change[0], "expected_revision": change[1]}
        )
        if isinstance(change, LocalGrantSpec):
            subject = change.subject
        else:
            # Release any grant-row lock from this lookup before taking account locks. Only the subject is a hint.
            async with s.read_view(self.repository) as view:
                hint = await view.get_local_grant(change[0])
                if hint is None:
                    self._require_grant_access(await live_principal(view, principal, credential_grants))
                    raise s.NotFoundError("Local grant not found")
                subject = hint.subject
        async with self.repository.transaction() as tx:
            # The receipt lock can itself block, even on a retry. Don't expose a
            # replay or a fingerprint conflict until the issuer is reauthorized.
            receipt = await tx.get_idempotency(scope, operation, key)
            scope_enabled = isinstance(change, LocalGrantSpec) and await _grant_scope_enabled(tx, change)
            await self._lock_resource_caps(tx, subject)
            # Reciprocal issues must lock both rows in the same order before
            # either authority or expiry is sampled. Revocation only needs the issuer.
            if isinstance(change, LocalGrantSpec):
                for account in sorted({subject, principal.subject}):
                    await tx.get_user(account)
            actor = await live_principal(tx, principal, credential_grants)
            self._require_grant_access(actor)
            if receipt is not None:
                replay = await self._replay_or_none(
                    tx, scope, operation, key, fingerprint, tx.get_local_grant, "local grant"
                )
                if replay is not None:
                    return replay, True
            now = s.utcnow()
            if isinstance(change, LocalGrantSpec):
                _, _, vetoes = await self._grant_target(tx, actor, change, now, scope_enabled)
                if vetoes:
                    raise s.AuthorizationError("; ".join(vetoes))
                grant = rec.LocalGrantRecord(
                    id=f"local_{secrets.token_hex(8)}", issuer=actor.subject, created_at=now, **change.model_dump()
                )
                action = "local_grant.issued"
            else:
                grant_id, revision = change
                current = s.require_record(await tx.get_local_grant(grant_id), "local grant", grant_id)
                if current.subject != subject or current.revision != revision or current.revoked_at is not None:
                    raise s.ConflictError("Local grant revision changed or already revoked")
                grant = current.model_copy(
                    update={"revoked_at": now, "revoked_by": actor.subject, "revision": revision + 1}
                )
                action = "local_grant.revoked"
            await tx.put_local_grant(grant)
            await self._record_idempotency(tx, scope, operation, key, fingerprint, "local_grant", grant.id)
            await self._audit_scoped(
                tx,
                actor,
                "local_grant",
                grant.id,
                action,
                grant.model_dump(mode="json", exclude={"reason"}),
                scope=(grant.org_id, grant.project_id),
            )
            return grant, False
