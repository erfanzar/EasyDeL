# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s
from eyvan.server.service.services import ReplicaObservation, plan_replica_lifecycle


async def _require_operated_service(service_mixin, tx, principal: s.Principal, service_id: str) -> s.WorkloadRecord:
    service = await tx.get_workload(service_id)
    if service is None or service.coordination_kind is not s.CoordinationKind.SERVICE:
        raise s.NotFoundError(f"service {service_id!r} was not found")
    service_mixin._auth(principal, s.Permission.OPERATE, service.org_id, service.project_id)
    return service


async def _record_service_decision(
    tx, service_id: str, kind, from_r: int, to_r: int, reason: str, observed, history_limit: int, **extra
) -> s.ServiceDecisionRecord:
    newest = await tx.list_service_decisions(service_id, limit=1)
    decision = s.ServiceDecisionRecord(
        service_id=service_id,
        sequence=1 if not newest else newest[0].sequence + 1,
        kind=kind,
        from_replicas=from_r,
        to_replicas=to_r,
        reason=reason[:512],
        observed=observed,
        **extra,
    )
    await tx.put_service_decision(decision)
    if history_limit > 0 and decision.sequence > history_limit:
        await tx.delete_service_decisions_before(service_id, sequence=decision.sequence - history_limit + 1)
    return decision


class ServicesMixin:
    """Transactional services operations."""

    @staticmethod
    def _validate_secret_mounts(spec: s.WorkloadDefinition, policy: s.PolicyRecord | None) -> None:
        if not spec.secret_mounts:
            return
        allowed = () if policy is None else policy.allowed_secret_references
        for name, ref in sorted(spec.secret_mounts.items()):
            if s.matching_secret_reference_root(ref, allowed) is None:
                raise s.AuthorizationError(
                    f"secret reference {ref!r} for {name} is not permitted in this project; "
                    "add a scheme-aware root to the project policy's allowed_secret_references"
                )

    async def submit_service(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        spec: s.WorkloadDefinition,
        policy: s.ServicePolicy,
        idempotency_key: str,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Create an inert service coordinator whose children are its replicas."""
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        await self._authorize_callable_spec(spec, org_id=org_id, project_id=project_id)
        stored_spec = spec.model_copy(update={"metadata": {**spec.metadata, **s.service_metadata(policy)}})
        key, fp = self._idemp_key_fp(idempotency_key, stored_spec)
        async with self.repository.transaction() as tx:
            await self._require_registered_scope(tx, org_id, project_id)
            return await self._store_workload(
                tx,
                principal,
                org_id=org_id,
                project_id=project_id,
                spec=stored_spec,
                operation="service.create",
                key=key,
                fingerprint=fp,
                schedulable=False,
                coordination_kind=s.CoordinationKind.SERVICE,
            )

    async def register_service_endpoint(self, *, workload: s.WorkloadRecord, endpoint: str) -> s.WorkloadRecord:
        """Record a replica's serving endpoint once ready, resetting prior health rows on change."""
        if not endpoint.strip() or endpoint != endpoint.strip():
            raise s.InputError("a service endpoint must be non-empty and trimmed")
        if workload.state in s.TERMINAL_WORKLOAD_STATES:
            raise s.ConflictError(f"workload {workload.id!r} is {workload.state.value} and cannot register an endpoint")
        async with self.repository.transaction() as tx:
            # Lock health rows before replica to match probe/replacement lock order.
            if workload.parent_workload_id is not None:
                await tx.list_service_replica_health(workload.parent_workload_id)
            cur = await self._require_workload(tx, workload.id)
            if cur.generation != workload.generation:
                raise s.ConflictError(f"workload {workload.id!r} has moved to generation {cur.generation}")
            if cur.state in s.TERMINAL_WORKLOAD_STATES:
                raise s.ConflictError(f"workload {cur.id!r} is {cur.state.value} and cannot register an endpoint")
            if cur.service_endpoint == endpoint:
                return cur
            if cur.parent_workload_id is not None:
                await tx.delete_service_replica_health(cur.parent_workload_id, cur.id)
            ts = max(s.utcnow(), cur.updated_at + s.timedelta(microseconds=1))
            stored = cur.model_copy(update={"service_endpoint": endpoint, "updated_at": ts})
            await tx.put_workload(stored)
            return stored

    async def service_endpoints(self, principal: s.Principal, service_id: str) -> list[s.JsonObject]:
        """Return endpoints of running current-revision replicas."""
        service = await self.get_workload(principal, service_id)
        async with self._read_session() as tx:
            children = await tx.list_child_workloads(service_id)
        policy = s.service_policy(service.spec.metadata)
        revision = "" if policy is None else policy.revision
        return [
            {"workload_id": c.id, "endpoint": c.service_endpoint, "revision": c.spec.metadata.get(s.CHILD_REVISION, "")}
            for c in children
            if c.state is s.WorkloadState.RUNNING
            and c.service_endpoint
            and (not revision or c.spec.metadata.get(s.CHILD_REVISION, "") == revision)
        ]

    async def service_health(self, principal: s.Principal, service_id: str) -> list[s.JsonObject]:
        """Return durable health state and counters for every live replica."""
        service = await self.get_workload(principal, service_id)
        policy = s.service_policy(service.spec.metadata)
        async with self._read_session() as tx:
            children = await tx.list_child_workloads(service_id)
            health = {r.replica_id: r for r in await tx.list_service_replica_health(service_id)}
        replicas: list[s.JsonObject] = []
        for child in children:
            if child.state in s.TERMINAL_WORKLOAD_STATES:
                continue
            rec = health.get(child.id)
            if rec is not None and (
                rec.replica_generation != child.generation or rec.endpoint != child.service_endpoint
            ):
                rec = None
            state = s.ServiceReplicaHealthState.UNKNOWN if policy is None else s.replica_health_state(child, rec, policy)
            replicas.append(
                {
                    "workload_id": child.id,
                    "generation": child.generation,
                    "revision": child.spec.metadata.get(s.CHILD_REVISION, ""),
                    "endpoint": child.service_endpoint,
                    "health": state.value,
                    "last_outcome": None if rec is None else rec.last_outcome.value,
                    "last_detail": None if rec is None else rec.last_detail,
                    "consecutive_failures": 0 if rec is None else rec.consecutive_failures,
                    "consecutive_unknowns": 0 if rec is None else rec.consecutive_unknowns,
                    "last_success_at": None if rec is None else rec.last_success_at,
                    "observed_at": None if rec is None else rec.observed_at,
                    "observed_load": None if rec is None else rec.observed_load,
                }
            )
        return replicas

    async def service_decisions(
        self, principal: s.Principal, service_id: str, *, limit: int = 50
    ) -> list[s.ServiceDecisionRecord]:
        await self.get_workload(principal, service_id)
        async with self._read_session() as tx:
            return await tx.list_service_decisions(service_id, limit=limit)

    async def replace_service_replica(
        self,
        principal: s.Principal,
        *,
        service_id: str,
        replica_id: str,
        expected_generation: int,
        reason: str,
        observed: s.ServiceObservation,
        history_limit: int = 50,
    ) -> s.ServiceDecisionRecord | None:
        """Retire one replica under generation and re-verified lifecycle fences, or return ``None``."""
        if not reason.strip():
            raise s.InputError("a replica replacement must record why")
        async with self.repository.transaction() as tx:
            service = await _require_operated_service(self, tx, principal, service_id)
            declared = s.service_policy(service.spec.metadata)
            if (
                declared is None
                or service.state in s.TERMINAL_WORKLOAD_STATES
                or service.state is s.WorkloadState.CANCELLING
            ):
                return None
            health = {r.replica_id: r for r in await tx.list_service_replica_health(service_id)}
            replica = await tx.get_workload(replica_id)
            if (
                replica is None
                or replica.parent_workload_id != service_id
                or replica.generation != expected_generation
                or replica.state in s.TERMINAL_WORKLOAD_STATES
                or replica.state is s.WorkloadState.CANCELLING
                or await self._preemption_execution_started(tx, replica)
            ):
                return None
            lease = None if replica.lease_id is None else await tx.get_lease(replica.lease_id)
            cell = None if lease is None else await tx.get_cell(lease.cell_id)
            (verdict,) = plan_replica_lifecycle(
                declared, [ReplicaObservation(replica=replica, lease=lease, cell=cell, health=health.get(replica_id))]
            )
            if not verdict.replace:
                return None
            await self._cancel_one(tx, principal, replica, "service.replica_replaced")
            return await _record_service_decision(
                tx,
                service_id,
                s.ServiceDecisionKind.REPLACE_REPLICA,
                declared.replicas,
                declared.replicas,
                verdict.reason,
                observed,
                history_limit,
                replica_id=replica_id,
                replica_generation=expected_generation,
            )

    async def scale_service(
        self,
        principal: s.Principal,
        *,
        service_id: str,
        expected_generation: int,
        from_replicas: int,
        to_replicas: int,
        reason: str,
        observed: s.ServiceObservation,
        history_limit: int = 50,
    ) -> s.ServiceDecisionRecord | None:
        """Commit one generation- and replica-count-fenced scaling change, or return ``None``."""
        if not reason.strip():
            raise s.InputError("a scaling decision must record why")
        if to_replicas < 0:
            raise s.InputError("a service cannot be scaled to a negative replica count")
        async with self.repository.transaction() as tx:
            service = await _require_operated_service(self, tx, principal, service_id)
            if service.generation != expected_generation or service.state in s.TERMINAL_WORKLOAD_STATES:
                return None
            declared = s.service_policy(service.spec.metadata)
            if declared is None or declared.replicas != from_replicas or to_replicas == from_replicas:
                return None
            meta = s.scaled_service_metadata(service.spec.metadata, replicas=to_replicas)
            scaled = service.spec.model_copy(update={"metadata": meta})
            await tx.put_workload(service.model_copy(update={"spec": scaled, "updated_at": s.utcnow()}))
            kind = s.ServiceDecisionKind.SCALE_OUT if to_replicas > from_replicas else s.ServiceDecisionKind.SCALE_IN
            decision = await _record_service_decision(
                tx, service_id, kind, from_replicas, to_replicas, reason, observed, history_limit
            )
            ev = {
                "from_replicas": from_replicas,
                "to_replicas": to_replicas,
                "reason": decision.reason,
                "decision_sequence": decision.sequence,
            }
            await self._audit(tx, principal, service, "service.scaled", ev)
            return decision
