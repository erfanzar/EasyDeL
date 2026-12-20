# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Transactional control-plane operations for Eyvan managed inference deployments."""

from __future__ import annotations

import collections
import secrets
import typing as tp
from dataclasses import dataclass
from datetime import datetime

from eyvan import records as rec
from eyvan.identity.inference_keys import InferenceKeySealer, hash_inference_api_key, verify_inference_api_key_digest
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service import _inference_helpers as _ih
from eyvan.server.service import deployment_review as review
from eyvan.server.service._control_plane import shared as _sh
from eyvan.server.service._inference_mutations import _inf_audit, _inf_bump_ts, _inf_save_and_audit, _pause_target

_DS = rec.InferenceDeploymentState
_RS = rec.InferenceReplicaState
_UNSET: tp.Any = object()
_MAX_INFERENCE_DECISIONS = 200
_MAX_TELEMETRY_HISTORY_POINTS = 360
_MAX_OBSERVED_CELL_HEAD_IPS = 4096
_MAX_TELEMETRY_HISTORY_DEPLOYMENTS = 2048
_INFERENCE_CONTROLLER_PRINCIPAL = rec.Principal(subject="system:inference-controller")
_ROUTABLE_STATES = frozenset({_DS.ACTIVE, _DS.SCALED_TO_ZERO})
_INACTIVE_STATES = frozenset({_DS.DELETED, _DS.DELETING})
_CONTROLLER_STATES = frozenset({_DS.ACTIVE, _DS.PAUSED, _DS.SCALED_TO_ZERO, _DS.DELETING})


@dataclass(frozen=True, slots=True)
class InferenceDeploymentDetailView:
    deployment: rec.InferenceDeploymentRecord
    replicas: tuple[rec.InferenceReplicaRecord, ...]
    decisions: tuple[rec.InferenceDecisionRecord, ...]
    can_manage: bool


@dataclass(frozen=True, slots=True)
class InferenceRoutingSnapshot:
    deployment: rec.InferenceDeploymentRecord
    replicas: tuple[rec.InferenceReplicaRecord, ...]
    cell_head_ips: dict[str, str]

    @property
    def awake(self) -> bool:
        return self.deployment.state is _DS.ACTIVE and self.deployment.desired_replicas > 0

    def routable_for(self, authenticated: rec.InferenceDeploymentRecord) -> bool:
        return _same_routing_generation(self.deployment, authenticated)

    def allows_replica(self, replica: rec.InferenceReplicaRecord) -> bool:
        # A manual drain notice precedes the controller's DRAINING transition.
        notice = replica.interruption_notice
        return (
            replica.deployment_id == self.deployment.id
            and replica.deployment_revision == self.deployment.revision
            and replica.state in {_RS.READY, _RS.PREEMPTION_WARN}
            and bool(replica.endpoint_url)
            and (notice is None or notice.kind is not rec.InterruptionKind.OPERATOR_DRAIN)
        )


def _same_routing_generation(cur: rec.InferenceDeploymentRecord, expected: rec.InferenceDeploymentRecord) -> bool:
    # Scaling (including a concurrent wake) may change updated_at without replacing the serving generation.
    return (
        cur.state in _ROUTABLE_STATES
        and expected.state in _ROUTABLE_STATES
        and cur.id == expected.id
        and cur.org_id == expected.org_id
        and cur.project_id == expected.project_id
        and cur.coordinator_workload_id == expected.coordinator_workload_id
        and cur.revision == expected.revision
        and cur.api_key_sha256 == expected.api_key_sha256
    )


async def _inf_save_replica_notice(
    tx: RepositorySession,
    replica: rec.InferenceReplicaRecord,
    notice: rec.HostInterruptionNotice,
    dep: rec.InferenceDeploymentRecord | None,
    actor: str,
    action: str,
    payload: tp.Mapping[str, tp.Any],
    now: datetime | None = None,
) -> rec.InferenceReplicaRecord:
    updated = replica.model_copy(
        update={"interruption_notice": notice, "updated_at": _inf_bump_ts(replica.updated_at, now)}
    )
    await tx.put_inference_replica(updated)
    if dep is not None:
        await _inf_audit(tx, actor, dep, action, payload=payload)
    return updated


class InferenceDeploymentsMixin:
    """Transactional CRUD, key sealing, interruption intake, and controller mutations."""

    inference_sealer: InferenceKeySealer | None = None

    def _cell_head_ip_cache(self) -> dict[str, str]:
        return self.__dict__.setdefault("_observed_cell_head_ips", {})

    def record_cell_head_ip(self, cell_id: str, head_ip: str) -> None:
        if cell_id and (cleaned := head_ip.strip()):
            cache = self._cell_head_ip_cache()
            cache[cell_id] = cleaned
            if len(cache) > _MAX_OBSERVED_CELL_HEAD_IPS:
                cache.pop(next(iter(cache)))

    def clear_cell_head_ip(self, cell_id: str) -> None:
        self._cell_head_ip_cache().pop(cell_id, None)

    def get_cell_head_ip(self, cell_id: str) -> str | None:
        return self._cell_head_ip_cache().get(cell_id)

    def _telemetry_history_store(self) -> dict[str, collections.deque[dict[str, tp.Any]]]:
        return self.__dict__.setdefault("_inference_telemetry_history", {})

    def record_inference_telemetry_sample(self, deployment_id: str, sample: dict[str, tp.Any]) -> None:
        if deployment_id:
            store = self._telemetry_history_store()
            buf = store.get(deployment_id)
            if buf is None:
                if len(store) >= _MAX_TELEMETRY_HISTORY_DEPLOYMENTS:
                    store.pop(next(iter(store)))
                buf = store[deployment_id] = collections.deque(maxlen=_MAX_TELEMETRY_HISTORY_POINTS)
            buf.append(dict(sample))

    def get_inference_telemetry_history(self, deployment_id: str, *, limit: int = 120) -> list[dict[str, tp.Any]]:
        buf = self._telemetry_history_store().get(deployment_id)
        return [] if not buf or limit <= 0 else (list(buf) if len(buf) <= limit else list(buf)[-limit:])

    def _inference_sealer(self) -> InferenceKeySealer:
        if self.inference_sealer is None:
            raise _sh.UnavailableError("this plane has no server secret configured to protect inference deployment keys")
        return self.inference_sealer

    async def _inf_load_deployment(
        self,
        tx: RepositorySession,
        principal: rec.Principal,
        deployment_id: str,
        *,
        manage: bool = False,
        allow_reviewed: bool = False,
        verb: str = "view",
        reject_deleting: bool = False,
    ) -> rec.InferenceDeploymentRecord:
        dep = await tx.get_inference_deployment(deployment_id)
        if dep is None or dep.state is _DS.DELETED:
            raise _sh.NotFoundError(f"inference deployment {deployment_id!r} was not found")
        check = _ih.can_manage_inference_deployment if manage else _ih.can_view_inference_deployment
        if not check(self.authorizer, principal, dep):
            raise _sh.AuthorizationError(f"{principal.subject!r} may not {verb} inference deployment {deployment_id!r}")
        if reject_deleting and dep.state is _DS.DELETING:
            raise _sh.ConflictError(f"inference deployment {deployment_id!r} is deleting")
        if manage and dep.reviewed_hourly_limit is not None and not allow_reviewed:
            raise _sh.ConflictError("Use a dashboard lifecycle approval for this reviewed deployment")
        return dep

    async def _inf_cancel_live_workload(
        self,
        tx: RepositorySession,
        principal: rec.Principal,
        wl: rec.WorkloadRecord | None,
        action: str,
        *,
        skip_cancelling: bool = True,
    ) -> None:
        if (
            wl is None
            or wl.state in _sh.TERMINAL_WORKLOAD_STATES
            or (skip_cancelling and wl.state is rec.WorkloadState.CANCELLING)
        ):
            return
        await self._cancel_one(tx, principal, wl, action)

    async def _hydrate_and_validate_engine_spec(
        self,
        tx: RepositorySession,
        principal: rec.Principal,
        org_id: str,
        project_id: str,
        engine_spec: rec.InferenceEngineSpec,
        capacity_policy: rec.InferenceCapacityPolicy,
    ) -> rec.InferenceEngineSpec:
        resolved = engine_spec
        if resolved.workflow_id:
            # Hydration inherits environment and secret mounts, so visibility alone is not enough.
            wf = await self._wf_load_visible(
                tx, principal, resolved.workflow_id, org_id=org_id, project_id=project_id, manage_verb="deploy"
            )
            rev = await self._wf_require_rev(tx, wf.id, resolved.workflow_version or wf.latest_version)
            resolved = _ih.merge_workflow_revision_into_engine_spec(resolved, rev, wf.id)
        policy = await tx.get_policy(org_id, project_id) if resolved.secret_mounts else None
        return _ih.validate_hydrated_engine_spec(resolved, capacity_policy, policy)

    async def create_inference_deployment(
        self,
        principal: rec.Principal,
        *,
        org_id: str,
        project_id: str,
        slug: str,
        name: str,
        engine_spec: rec.InferenceEngineSpec,
        capacity_policy: rec.InferenceCapacityPolicy,
        drain_policy: rec.InferenceDrainPolicy | None = None,
        autoscale_policy: rec.InferenceAutoscalePolicy | None = None,
        router_policy: rec.InferenceRouterPolicy | None = None,
        description: str = "",
        api_key: str | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[rec.InferenceDeploymentRecord, str | None, bool]:
        self._auth(principal, rec.Permission.SUBMIT, org_id, project_id)
        clean_slug = slug.strip().lower()
        clean_name = name.strip()
        if not clean_name:
            raise _sh.InputError("inference deployment name must not be empty")
        drain = drain_policy or rec.InferenceDrainPolicy()
        auto = autoscale_policy or rec.InferenceAutoscalePolicy()
        router = router_policy or rec.InferenceRouterPolicy()
        scope = _sh._scope(org_id, project_id)
        idem_key, fp = self._idemp_key_fp(
            idempotency_key or f"inf-create:{clean_slug}:{secrets.token_hex(8)}",
            {
                "slug": clean_slug,
                "name": clean_name,
                "engine_spec": engine_spec.model_dump(mode="json"),
                "capacity_policy": capacity_policy.model_dump(mode="json"),
                "drain_policy": drain.model_dump(mode="json"),
                "autoscale_policy": auto.model_dump(mode="json"),
                "router_policy": router.model_dump(mode="json"),
            },
        )
        async with self.repository.transaction() as tx:
            await self._require_registered_scope(tx, org_id, project_id)
            if (
                replayed := await self._replay_or_none(
                    tx, scope, "inference.create", idem_key, fp, tx.get_inference_deployment, "inference deployment"
                )
            ) is not None:
                return replayed, None, True
            if (
                by_slug := await tx.get_inference_deployment_by_slug(org_id, project_id, clean_slug)
            ) is not None and by_slug.state is not _DS.DELETED:
                raise _sh.ConflictError(
                    f"inference deployment slug {clean_slug!r} already exists in {org_id}/{project_id}"
                )
            hydrated = await self._hydrate_and_validate_engine_spec(
                tx, principal, org_id, project_id, engine_spec, capacity_policy
            )
            dep, raw_key = await self._persist_inference_deployment(
                tx,
                principal,
                org_id=org_id,
                project_id=project_id,
                clean_slug=clean_slug,
                clean_name=clean_name,
                hydrated=hydrated,
                capacity_policy=capacity_policy,
                auto=auto,
                drain=drain,
                router=router,
                scope=scope,
                idem_key=idem_key,
                api_key=api_key,
                description=description,
            )
            await self._record_idempotency(tx, scope, "inference.create", idem_key, fp, "inference_deployment", dep.id)
            return dep, raw_key, False

    async def _persist_inference_deployment(
        self,
        tx: RepositorySession,
        principal: rec.Principal,
        *,
        org_id: str,
        project_id: str,
        clean_slug: str,
        clean_name: str,
        hydrated: rec.InferenceEngineSpec,
        capacity_policy: rec.InferenceCapacityPolicy,
        auto: rec.InferenceAutoscalePolicy,
        drain: rec.InferenceDrainPolicy,
        router: rec.InferenceRouterPolicy,
        scope: str,
        idem_key: str,
        api_key: str | None = None,
        description: str = "",
        reviewed_hourly_limit: float | None = None,
    ) -> tuple[rec.InferenceDeploymentRecord, str]:
        sealer = self._inference_sealer()
        raw_key, key_sha, key_prefix = _ih.prepare_inference_key(api_key)
        _ih.require_esurge_key_length(hydrated.engine, raw_key)
        if await tx.get_inference_deployment_by_api_key_sha256(key_sha) is not None:
            raise _sh.ConflictError("this inference API key is already assigned to another deployment")
        dep_id = f"inf_{secrets.token_hex(8)}"
        now = _sh.utcnow()
        coord_spec = _ih.build_coordinator_workload_definition(dep_id, clean_slug, hydrated, capacity_policy)
        coord, _ = await self._store_workload(
            tx,
            principal,
            org_id=org_id,
            project_id=project_id,
            spec=coord_spec,
            scope=scope,
            operation="inference.coordinator.create",
            key=f"{idem_key}:coord",
            fingerprint=_sh._fingerprint(coord_spec),
            schedulable=False,
            coordination_kind=rec.CoordinationKind.SERVICE,
        )
        desired = auto.target_replicas
        state = _DS.SCALED_TO_ZERO if desired == 0 else _DS.ACTIVE
        dep = rec.InferenceDeploymentRecord(
            id=dep_id,
            slug=clean_slug,
            name=clean_name,
            description=description.strip(),
            org_id=org_id,
            project_id=project_id,
            owner=principal.subject,
            coordinator_workload_id=coord.id,
            reviewed_hourly_limit=reviewed_hourly_limit,
            state=state,
            desired_replicas=desired,
            revision=1,
            engine_spec=hydrated,
            capacity_policy=capacity_policy,
            drain_policy=drain,
            autoscale_policy=auto,
            router_policy=router,
            api_key_sealed=sealer.seal(dep_id, raw_key),
            api_key_sha256=key_sha,
            api_key_prefix=key_prefix,
            api_key_rotated_at=now,
            created_at=now,
            updated_at=now,
        )
        await tx.put_inference_deployment(dep)
        await _inf_audit(tx, principal.subject, dep, "inference_deployment.created", new_state=state.value)
        return dep, raw_key

    async def list_inference_deployments(
        self,
        principal: rec.Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        state: rec.InferenceDeploymentState | None = None,
    ) -> list[rec.InferenceDeploymentRecord]:
        async with self._read_session() as tx:
            items = await tx.list_inference_deployments(org_id=org_id, project_id=project_id, state=state)
        return [
            d
            for d in items
            if d.state is not _DS.DELETED and _ih.can_view_inference_deployment(self.authorizer, principal, d)
        ]

    async def get_inference_deployment(
        self, principal: rec.Principal, deployment_id: str
    ) -> rec.InferenceDeploymentRecord:
        async with self._read_session() as tx:
            return await self._inf_load_deployment(tx, principal, deployment_id)

    async def get_inference_deployment_detail(
        self, principal: rec.Principal, deployment_id: str, *, decisions_limit: int = 50
    ) -> InferenceDeploymentDetailView:
        async with self._read_session() as tx:
            dep = await self._inf_load_deployment(tx, principal, deployment_id)
            replicas = await tx.list_inference_replicas(dep.id)
            decisions = await tx.list_inference_decisions(dep.id, limit=decisions_limit)
        return InferenceDeploymentDetailView(
            dep, tuple(replicas), tuple(decisions), _ih.can_manage_inference_deployment(self.authorizer, principal, dep)
        )

    async def update_inference_deployment(
        self,
        principal: rec.Principal,
        deployment_id: str,
        *,
        name: str | object = _UNSET,
        description: str | object = _UNSET,
        engine_spec: rec.InferenceEngineSpec | object = _UNSET,
        capacity_policy: rec.InferenceCapacityPolicy | object = _UNSET,
        drain_policy: rec.InferenceDrainPolicy | object = _UNSET,
        autoscale_policy: rec.InferenceAutoscalePolicy | object = _UNSET,
        router_policy: rec.InferenceRouterPolicy | object = _UNSET,
    ) -> rec.InferenceDeploymentRecord:
        async with self.repository.transaction() as tx:
            cur = await self._inf_load_deployment(
                tx, principal, deployment_id, manage=True, verb="update", reject_deleting=True
            )
            updates: dict[str, tp.Any] = {}
            bump_rev = False
            if name is not _UNSET:
                if not isinstance(name, str) or not name.strip():
                    raise _sh.InputError("inference deployment name must be a non-empty string")
                updates["name"] = name.strip()
            if isinstance(description, str):
                updates["description"] = description.strip()
            eff_cap = (
                capacity_policy if isinstance(capacity_policy, rec.InferenceCapacityPolicy) else cur.capacity_policy
            )
            if isinstance(engine_spec, rec.InferenceEngineSpec):
                hydrated = await self._hydrate_and_validate_engine_spec(
                    tx, principal, cur.org_id, cur.project_id, engine_spec, eff_cap
                )
                if hydrated != cur.engine_spec:
                    updates["engine_spec"] = hydrated
                    bump_rev = True
            if isinstance(capacity_policy, rec.InferenceCapacityPolicy) and capacity_policy != cur.capacity_policy:
                updates["capacity_policy"] = capacity_policy
                bump_rev = True
            for key, val, expected in (
                ("drain_policy", drain_policy, rec.InferenceDrainPolicy),
                ("autoscale_policy", autoscale_policy, rec.InferenceAutoscalePolicy),
                ("router_policy", router_policy, rec.InferenceRouterPolicy),
            ):
                if isinstance(val, expected):
                    updates[key] = val
            if isinstance(autoscale_policy, rec.InferenceAutoscalePolicy):
                clamped = min(max(cur.desired_replicas, autoscale_policy.min_replicas), autoscale_policy.max_replicas)
                if clamped != cur.desired_replicas:
                    updates["desired_replicas"] = clamped
            if bump_rev:
                updates["revision"] = cur.revision + 1
            if not updates:
                return cur
            return (await _inf_save_and_audit(tx, cur, updates, principal.subject, "inference_deployment.updated"))[0]

    async def scale_inference_deployment(
        self,
        principal: rec.Principal,
        deployment_id: str,
        *,
        desired_replicas: int,
        min_replicas: int | None = None,
        max_replicas: int | None = None,
    ) -> rec.InferenceDeploymentRecord:
        async with self.repository.transaction() as tx:
            cur = await self._inf_load_deployment(
                tx, principal, deployment_id, manage=True, verb="scale", reject_deleting=True
            )
            return await self._scale_in_tx(tx, principal, cur, desired_replicas, min_replicas, max_replicas)

    async def _scale_in_tx(
        self,
        tx: RepositorySession,
        principal: rec.Principal,
        cur: rec.InferenceDeploymentRecord,
        desired_replicas: int,
        min_replicas: int | None,
        max_replicas: int | None,
    ) -> rec.InferenceDeploymentRecord:
        new_auto, new_state, kind = _ih.compute_deployment_scale(cur, desired_replicas, min_replicas, max_replicas)
        updated, now = await _inf_save_and_audit(
            tx,
            cur,
            {"desired_replicas": desired_replicas, "autoscale_policy": new_auto, "state": new_state},
            principal.subject,
            "inference_deployment.scaled",
            payload={"from_replicas": cur.desired_replicas, "to_replicas": desired_replicas},
        )
        await self._append_decision_in_tx(
            tx,
            updated.id,
            kind,
            cur.desired_replicas,
            desired_replicas,
            f"operator {principal.subject} scaled deployment to {desired_replicas} replicas",
            now=now,
        )
        return updated

    async def pause_inference_deployment(
        self, principal: rec.Principal, deployment_id: str
    ) -> rec.InferenceDeploymentRecord:
        return await self._set_deployment_paused(principal, deployment_id, paused=True)

    async def resume_inference_deployment(
        self, principal: rec.Principal, deployment_id: str
    ) -> rec.InferenceDeploymentRecord:
        return await self._set_deployment_paused(principal, deployment_id, paused=False)

    async def _set_deployment_paused(
        self, principal: rec.Principal, deployment_id: str, *, paused: bool
    ) -> rec.InferenceDeploymentRecord:
        async with self.repository.transaction() as tx:
            cur = await self._inf_load_deployment(
                tx, principal, deployment_id, manage=True, verb="modify", reject_deleting=True
            )
            target = _pause_target(cur, paused)
            if cur.state is target:
                return cur
            action = "inference_deployment.paused" if paused else "inference_deployment.resumed"
            return (await _inf_save_and_audit(tx, cur, {"state": target}, principal.subject, action))[0]

    async def delete_inference_deployment(self, principal: rec.Principal, deployment_id: str) -> None:
        async with self.repository.transaction() as tx:
            cur = await self._inf_load_deployment(tx, principal, deployment_id, manage=True, verb="delete")
            await self._inf_cancel_live_workload(
                tx,
                principal,
                await tx.get_workload(cur.coordinator_workload_id),
                "inference_deployment.coordinator_cancelled",
                skip_cancelling=False,
            )
            for child in await tx.list_child_workloads(cur.coordinator_workload_id):
                await self._inf_cancel_live_workload(tx, principal, child, "inference_deployment.replica_cancelled")
            await _inf_audit(
                tx,
                principal.subject,
                cur,
                "inference_deployment.deleted",
                previous_state=cur.state.value,
                new_state=_DS.DELETED.value,
            )
            await tx.delete_inference_deployment(deployment_id)
            self._telemetry_history_store().pop(deployment_id, None)

    async def reveal_inference_api_key(self, principal: rec.Principal, deployment_id: str) -> tuple[str, str]:
        sealer = self._inference_sealer()
        async with self.repository.transaction() as tx:
            dep = await self._inf_load_deployment(
                tx, principal, deployment_id, manage=True, allow_reviewed=True, verb="reveal the API key for"
            )
            plaintext = sealer.open(dep.id, dep.api_key_sealed)
            await _inf_audit(
                tx,
                principal.subject,
                dep,
                "inference_deployment.api_key_revealed",
                payload={"api_key_prefix": dep.api_key_prefix},
            )
            return plaintext, dep.api_key_prefix

    async def rotate_inference_api_key(
        self, principal: rec.Principal, deployment_id: str, *, new_api_key: str | None = None
    ) -> tuple[rec.InferenceDeploymentRecord, str]:
        sealer = self._inference_sealer()
        raw_key, key_sha, key_prefix = _ih.prepare_inference_key(new_api_key)
        async with self.repository.transaction() as tx:
            cur = await self._inf_load_deployment(
                tx, principal, deployment_id, manage=True, allow_reviewed=True, verb="rotate the API key for"
            )
            _ih.require_esurge_key_length(cur.engine_spec.engine, raw_key)
            if (col := await tx.get_inference_deployment_by_api_key_sha256(key_sha)) is not None and col.id != cur.id:
                raise _sh.ConflictError("this inference API key is already assigned to another deployment")
            updated, _ = await _inf_save_and_audit(
                tx,
                cur,
                {
                    "api_key_sealed": sealer.seal(cur.id, raw_key),
                    "api_key_sha256": key_sha,
                    "api_key_prefix": key_prefix,
                    "api_key_rotated_at": _inf_bump_ts(cur.updated_at),
                    "revision": cur.revision + 1,
                },
                principal.subject,
                "inference_deployment.api_key_rotated",
                with_states=False,
                payload={"api_key_prefix": key_prefix},
            )
            return updated, raw_key

    async def drain_inference_replica(
        self,
        principal: rec.Principal,
        deployment_id: str,
        replica_id: str,
        *,
        reason: str = "operator requested graceful drain",
    ) -> rec.InferenceReplicaRecord:
        async with self.repository.transaction() as tx:
            dep = await self._inf_load_deployment(tx, principal, deployment_id, manage=True, verb="drain replicas of")
            replica = await tx.get_inference_replica(replica_id)
            if replica is None or replica.deployment_id != deployment_id:
                raise _sh.NotFoundError(f"inference replica {replica_id!r} was not found in {deployment_id!r}")
            now = _sh.utcnow()
            notice = rec.HostInterruptionNotice(
                kind=rec.InterruptionKind.OPERATOR_DRAIN,
                source=rec.InterruptionSource.OPERATOR,
                detected_at=now,
                notice_window_s=0,
                detail=reason[:512],
            )
            return await _inf_save_replica_notice(
                tx,
                replica,
                notice,
                dep,
                principal.subject,
                "inference_replica.drain_requested",
                {"replica_id": replica_id, "reason": reason[:200]},
                now,
            )

    async def list_inference_decisions(
        self, principal: rec.Principal, deployment_id: str, *, limit: int = 50
    ) -> list[rec.InferenceDecisionRecord]:
        await self.get_inference_deployment(principal, deployment_id)
        async with self._read_session() as tx:
            return await tx.list_inference_decisions(deployment_id, limit=limit)

    async def resolve_inference_deployment_by_api_key(self, presented_key: str) -> rec.InferenceDeploymentRecord | None:
        if not presented_key:
            return None
        async with self._read_session() as tx:
            dep = await tx.get_inference_deployment_by_api_key_sha256(hash_inference_api_key(presented_key))
        return (
            None
            if dep is None
            or dep.state not in _ROUTABLE_STATES
            or not verify_inference_api_key_digest(presented_key, dep.api_key_sha256)
            else dep
        )

    async def resolve_inference_deployment_for_routing(
        self,
        *,
        deployment_ref: str | None = None,
        model: str | None = None,
        org_id: str | None = None,
        project_id: str | None = None,
    ) -> rec.InferenceDeploymentRecord | None:
        async with self._read_session() as tx:
            if deployment_ref:
                if (direct := await tx.get_inference_deployment(deployment_ref)) is not None:
                    if (
                        direct.state not in _ROUTABLE_STATES
                        or (org_id is not None and direct.org_id != org_id)
                        or (project_id is not None and direct.project_id != project_id)
                    ):
                        return None
                    return direct
                if (
                    org_id
                    and project_id
                    and (by_slug := await tx.get_inference_deployment_by_slug(org_id, project_id, deployment_ref))
                    and by_slug.state in _ROUTABLE_STATES
                ):
                    return by_slug
            candidates = await tx.list_inference_deployments(
                org_id=org_id, project_id=project_id, states=_ROUTABLE_STATES
            )
            if deployment_ref:
                candidates = [d for d in candidates if d.slug == deployment_ref]
            elif model:
                candidates = [d for d in candidates if d.engine_spec.matches_model(model) or d.slug == model]
            return candidates[0] if len(candidates) == 1 else None

    async def list_routable_inference_deployments(
        self, *, org_id: str | None = None, project_id: str | None = None
    ) -> list[rec.InferenceDeploymentRecord]:
        async with self._read_session() as tx:
            return await tx.list_inference_deployments(org_id=org_id, project_id=project_id, states=_ROUTABLE_STATES)

    async def get_inference_routing_snapshot(self, deployment_id: str) -> InferenceRoutingSnapshot | None:
        async with self._read_session() as tx:
            dep = await tx.get_inference_deployment(deployment_id)
            if dep is None or dep.state is _DS.DELETED:
                return None
            replicas = await tx.list_inference_replicas(dep.id)
            cell_ips: dict[str, str] = {}
            for r in replicas:
                if r.cell_id and r.cell_id not in cell_ips:
                    obs = self.get_cell_head_ip(r.cell_id)
                    cell = await tx.get_cell(r.cell_id)
                    if head := (_ih.resolve_cell_head_ip(cell, observed_head_ip=obs) if cell is not None else obs):
                        cell_ips[r.cell_id] = head
        return InferenceRoutingSnapshot(dep, tuple(replicas), cell_ips)

    async def validate_inference_route(
        self, snapshot: InferenceRoutingSnapshot, candidate: rec.InferenceReplicaRecord
    ) -> bool:
        """Fence one ranked endpoint against current records without rebuilding the cached fleet snapshot."""
        async with self._read_session() as tx:
            dep = await tx.get_inference_deployment(snapshot.deployment.id)
            if (
                dep is None
                or not snapshot.awake
                or not snapshot.routable_for(dep)
                or dep.state is not _DS.ACTIVE
                or dep.desired_replicas != snapshot.deployment.desired_replicas
                or dep.updated_at != snapshot.deployment.updated_at
            ):
                raise _sh.NotFoundError("inference deployment changed during routing")
            replica = await tx.get_inference_replica(candidate.replica_id)
            if (
                replica is None
                or not snapshot.allows_replica(replica)
                or replica.workload_generation != candidate.workload_generation
                or replica.cell_id != candidate.cell_id
                or replica.endpoint_url != candidate.endpoint_url
            ):
                return False
            child = await tx.get_workload(replica.replica_id)
            return (
                child is not None
                and child.state is rec.WorkloadState.RUNNING
                and child.generation == replica.workload_generation
                and (child.service_endpoint is None or child.service_endpoint == replica.endpoint_url)
                and child.org_id == dep.org_id
                and child.project_id == dep.project_id
                and child.parent_workload_id == dep.coordinator_workload_id
                and child.spec.metadata.get(_ih.INFERENCE_ROLE_META) == "replica"
                and child.spec.metadata.get(_ih.INFERENCE_DEPLOYMENT_ID_META) == dep.id
                and child.spec.metadata.get(_ih.INFERENCE_REVISION_META) == str(dep.revision)
            )

    async def get_replica_runtime_config(self, *, workload: rec.WorkloadRecord) -> dict[str, tp.Any]:
        if workload.state in _sh.TERMINAL_WORKLOAD_STATES:
            raise _sh.ConflictError(f"replica workload {workload.id!r} is terminal ({workload.state.value})")
        sealer = self._inference_sealer()
        async with self._read_session() as tx:
            if (replica := await tx.get_inference_replica(workload.id)) is None:
                raise _sh.NotFoundError(f"workload {workload.id!r} is not an inference replica")
            dep = await tx.get_inference_deployment(replica.deployment_id)
            if dep is None or dep.state in _INACTIVE_STATES:
                raise _sh.NotFoundError(f"inference deployment {replica.deployment_id!r} is no longer active")
            if replica.deployment_revision != dep.revision:
                raise _sh.ConflictError("stale inference replica revision")
            if (cur_wl := await tx.get_workload(workload.id)) is None or cur_wl.generation != workload.generation:
                raise _sh.ConflictError(f"replica workload {workload.id!r} token generation is stale")
        return _ih.build_replica_runtime_payload(dep, replica, sealer.open(dep.id, dep.api_key_sealed))

    async def open_inference_deployment_key_internal(self, deployment_id: str) -> str:
        return await self._open_inference_key(deployment_id, _ROUTABLE_STATES)

    async def open_inference_telemetry_key_internal(self, deployment_id: str, *, revision: int | None = None) -> str:
        return await self._open_inference_key(deployment_id, _ROUTABLE_STATES | {_DS.PAUSED}, revision)

    async def _open_inference_key(
        self, deployment_id: str, states: frozenset[rec.InferenceDeploymentState], revision: int | None = None
    ) -> str:
        sealer = self._inference_sealer()
        async with self._read_session() as tx:
            dep = await tx.get_inference_deployment(deployment_id)
            if dep is None or dep.state not in states or (revision is not None and dep.revision != revision):
                raise _sh.NotFoundError(f"inference deployment {deployment_id!r} was not found")
        return sealer.open(dep.id, dep.api_key_sealed)

    async def record_replica_interruption(
        self,
        *,
        replica_id: str,
        notice: rec.HostInterruptionNotice,
        expected_cell_id: str | None = None,
        expected_workload_generation: int | None = None,
    ) -> rec.InferenceReplicaRecord:
        async with self.repository.transaction() as tx:
            rep = _sh.require_record(await tx.get_inference_replica(replica_id), "inference replica", replica_id)
            if rep.state in {_RS.REPLACING, _RS.TERMINATED} or (
                expected_cell_id is not None and rep.cell_id != expected_cell_id
            ):
                return rep
            if expected_workload_generation is not None:
                wl = await tx.get_workload(replica_id)
                if rep.workload_generation > expected_workload_generation or (
                    wl is not None and wl.generation != expected_workload_generation
                ):
                    return rep
            if _ih.should_suppress_interruption(rep.interruption_notice, notice):
                return rep
            return await _inf_save_replica_notice(
                tx,
                rep,
                notice,
                await tx.get_inference_deployment(rep.deployment_id),
                f"interruption:{notice.source.value}",
                "inference_replica.interruption_detected",
                {
                    "replica_id": rep.replica_id,
                    "kind": notice.kind.value,
                    "source": notice.source.value,
                    "notice_window_s": notice.notice_window_s,
                    "detail": notice.detail,
                },
            )

    async def touch_inference_deployment_request(self, deployment_id: str, *, now: datetime | None = None) -> None:
        ts = now or _sh.utcnow()
        async with self.repository.transaction() as tx:
            cur = await tx.get_inference_deployment(deployment_id)
            if (
                cur is None
                or cur.state not in _ROUTABLE_STATES
                or (cur.last_request_at is not None and (ts - cur.last_request_at).total_seconds() < 5.0)
            ):
                return
            await tx.put_inference_deployment(cur.model_copy(update={"last_request_at": ts}))

    async def wake_inference_deployment_from_zero(
        self, deployment_id: str, *, expected_deployment: rec.InferenceDeploymentRecord | None = None
    ) -> rec.InferenceDeploymentRecord:
        async with self.repository.transaction() as tx:
            cur = await tx.get_inference_deployment(deployment_id)
            if (
                cur is None
                or cur.state not in _ROUTABLE_STATES
                or (expected_deployment is not None and not _same_routing_generation(cur, expected_deployment))
            ):
                raise _sh.NotFoundError(f"inference deployment {deployment_id!r} was not found")
            now = _inf_bump_ts(cur.updated_at)
            if cur.state is not _DS.SCALED_TO_ZERO and cur.desired_replicas > 0:
                if cur.last_request_at is None or (now - cur.last_request_at).total_seconds() >= 1.0:
                    touched = cur.model_copy(update={"last_request_at": now})
                    await tx.put_inference_deployment(touched)
                    return touched
                return cur
            wake_target = min(cur.autoscale_policy.max_replicas, max(1, cur.autoscale_policy.min_replicas))
            updated = cur.model_copy(
                update={"state": _DS.ACTIVE, "desired_replicas": wake_target, "last_request_at": now, "updated_at": now}
            )
            await tx.put_inference_deployment(updated)
            await self._append_decision_in_tx(
                tx,
                updated.id,
                rec.InferenceDecisionKind.WAKE_FROM_ZERO,
                0,
                wake_target,
                "incoming inference request woke scaled-to-zero deployment",
                now=now,
            )
            return updated

    async def list_inference_deployments_for_controller(self) -> list[rec.InferenceDeploymentRecord]:
        async with self._read_session() as tx:
            return await tx.list_inference_deployments(states=_CONTROLLER_STATES)

    async def spawn_inference_replica(
        self,
        deployment_id: str,
        *,
        is_surge: bool = False,
        expected_predecessor: rec.InferenceReplicaRecord | None = None,
        reason: str = "reconcile",
        expected_deployment: rec.InferenceDeploymentRecord | None = None,
    ) -> rec.InferenceReplicaRecord | None:
        async with self.repository.transaction() as tx:
            dep = await tx.get_inference_deployment(deployment_id)
            if dep is None or dep.state is not _DS.ACTIVE or not review.same_snapshot(dep, expected_deployment):
                return None
            coord = await tx.get_workload(dep.coordinator_workload_id)
            if coord is None or coord.state in _sh.TERMINAL_WORKLOAD_STATES:
                return None
            old = None
            replacing_replica_id = None
            if expected_predecessor is not None:
                # Recheck the claim in the spawn transaction.
                replacing_replica_id = expected_predecessor.replica_id
                old = await tx.get_inference_replica(replacing_replica_id)
                if (
                    old is None
                    or old.deployment_id != dep.id
                    or old.deployment_revision != dep.revision
                    or old != expected_predecessor
                ):
                    return None
                previous = await tx.get_workload(replacing_replica_id)
                if previous is not None and previous.generation != old.workload_generation:
                    return None
                if old.replaced_by_replica_id is not None:
                    linked = await tx.get_inference_replica(old.replaced_by_replica_id)
                    if linked is not None and linked.state is not _RS.TERMINATED:
                        return None
            candidates = _ih.select_candidate_pools(await tx.list_capacity_pools(), dep)
            # Retiring workers still consume capacity until the cancellation is settled.
            children = await tx.list_child_workloads(dep.coordinator_workload_id)
            live = sum(child.state not in _sh.TERMINAL_WORKLOAD_STATES for child in children)
            if live >= dep.autoscale_policy.max_replicas + dep.drain_policy.max_surge_replicas:
                return None
            if dep.reviewed_hourly_limit is not None:
                review.hourly_quote(
                    candidates, dep.capacity_policy.pods, dep.autoscale_policy.max_replicas, dep.reviewed_hourly_limit
                )
                replicas = await tx.list_inference_replicas(dep.id)
                active = sum(row.state not in {_RS.TERMINATED, _RS.DRAINING, _RS.REPLACING} for row in replicas)
                if is_surge or active >= dep.desired_replicas or live >= dep.autoscale_policy.max_replicas:
                    return None
            token = secrets.token_hex(4)
            spec = _ih.build_replica_workload_definition(
                dep,
                candidates,
                f"inf-{dep.slug}-r{dep.revision}-{token}",
                is_surge=is_surge,
            )
            child, _ = await self._store_workload(
                tx,
                _INFERENCE_CONTROLLER_PRINCIPAL,
                org_id=dep.org_id,
                project_id=dep.project_id,
                spec=spec,
                scope=_sh._scope(dep.org_id, dep.project_id),
                operation="inference.replica.create",
                key=f"{dep.id}:{dep.revision}:{token}",
                fingerprint=_sh._fingerprint(spec),
                parent_workload_id=coord.id,
                expected_parent_generation=coord.generation,
                created_by=dep.owner,
            )
            now = _sh.utcnow()
            replica = rec.InferenceReplicaRecord(
                deployment_id=dep.id,
                replica_id=child.id,
                deployment_revision=dep.revision,
                workload_generation=child.generation,
                state=_RS.PROVISIONING,
                is_surge=is_surge,
                replacing_replica_id=replacing_replica_id,
                created_at=now,
                updated_at=now,
            )
            await tx.put_inference_replica(replica)
            if old is not None:
                await tx.put_inference_replica(
                    old.model_copy(
                        update={
                            "replaced_by_replica_id": replica.replica_id,
                            "updated_at": _inf_bump_ts(old.updated_at, now),
                        }
                    )
                )
            await _inf_audit(
                tx,
                _INFERENCE_CONTROLLER_PRINCIPAL.subject,
                dep,
                "inference_replica.spawned",
                payload={
                    "replica_id": replica.replica_id,
                    "is_surge": is_surge,
                    "replacing_replica_id": replacing_replica_id,
                    "reason": reason[:200],
                },
            )
            return replica

    async def apply_inference_replica_update(
        self,
        replica_id: str,
        *,
        cancel_workload: bool = False,
        expected_cell_id: str | None | object = _UNSET,
        expected_endpoint_url: str | None | object = _UNSET,
        expected_revision: int | None = None,
        expected_workload_generation: int | None = None,
        expected_states: frozenset[rec.InferenceReplicaState] | None = None,
        expected_deployment: rec.InferenceDeploymentRecord | None = None,
        **fields: tp.Any,
    ) -> rec.InferenceReplicaRecord | None:
        async with self.repository.transaction() as tx:
            dep = None
            if expected_deployment is not None:
                dep = await tx.get_inference_deployment(expected_deployment.id)
                if dep is None or not review.same_snapshot(dep, expected_deployment):
                    return None
            cur = await tx.get_inference_replica(replica_id)
            if (
                cur is None
                or (dep is not None and cur.deployment_id != dep.id)
                or (expected_revision is not None and cur.deployment_revision != expected_revision)
                or (expected_cell_id is not _UNSET and cur.cell_id != expected_cell_id)
                or (expected_endpoint_url is not _UNSET and cur.endpoint_url != expected_endpoint_url)
                or (expected_workload_generation is not None and cur.workload_generation != expected_workload_generation)
                or (expected_states is not None and cur.state not in expected_states)
            ):
                return None
            workload = await tx.get_workload(replica_id) if cancel_workload else None
            if workload is not None and workload.generation != cur.workload_generation:
                return None
            updates = _ih.compute_replica_update_fields(
                cur, dep or await tx.get_inference_deployment(cur.deployment_id), fields
            )
            updated = cur
            if updates:
                updated = cur.model_copy(update={**updates, "updated_at": _inf_bump_ts(cur.updated_at)})
                await tx.put_inference_replica(updated)
            if cancel_workload:
                await self._inf_cancel_live_workload(
                    tx, _INFERENCE_CONTROLLER_PRINCIPAL, workload, "inference_replica.retired"
                )
            return updated

    async def commit_inference_decision(
        self,
        deployment_id: str,
        *,
        desired_replicas: int | None = None,
        deployment_state: rec.InferenceDeploymentState | None = None,
        expected_deployment: rec.InferenceDeploymentRecord | None = None,
        **decision_kw: tp.Any,
    ) -> rec.InferenceDecisionRecord | None:
        async with self.repository.transaction() as tx:
            dep = await tx.get_inference_deployment(deployment_id)
            if dep is None or dep.state is _DS.DELETED or not review.same_snapshot(dep, expected_deployment):
                return None
            # Routing touches deliberately do not bump the operator revision.
            if (
                deployment_state is _DS.SCALED_TO_ZERO
                and expected_deployment is not None
                and dep.last_request_at != expected_deployment.last_request_at
            ):
                return None
            if desired_replicas is not None or deployment_state is not None:
                if dep.state is not _DS.ACTIVE:
                    return None
                if desired_replicas is not None and not (
                    dep.autoscale_policy.min_replicas <= desired_replicas <= dep.autoscale_policy.max_replicas
                ):
                    return None
            now = _inf_bump_ts(dep.updated_at)
            updates: dict[str, tp.Any] = {}
            if desired_replicas is not None and desired_replicas != dep.desired_replicas:
                updates["desired_replicas"] = desired_replicas
            if deployment_state is not None and deployment_state is not dep.state:
                updates["state"] = deployment_state
            if updates:
                await tx.put_inference_deployment(dep.model_copy(update={**updates, "updated_at": now}))
            return await self._append_decision_in_tx(tx, deployment_id, now=now, **decision_kw)

    @staticmethod
    async def _append_decision_in_tx(
        tx: RepositorySession,
        deployment_id: str,
        kind: rec.InferenceDecisionKind,
        from_replicas: int,
        to_replicas: int,
        reason: str,
        *,
        replica_id: str | None = None,
        replacement_replica_id: str | None = None,
        metrics_snapshot: dict[str, tp.Any] | None = None,
        now: datetime | None = None,
    ) -> rec.InferenceDecisionRecord:
        latest = await tx.list_inference_decisions(deployment_id, limit=1)
        next_seq = 1 if not latest else latest[0].sequence + 1
        decision = rec.InferenceDecisionRecord(
            deployment_id=deployment_id,
            sequence=next_seq,
            kind=kind,
            from_replicas=from_replicas,
            to_replicas=to_replicas,
            replica_id=replica_id,
            replacement_replica_id=replacement_replica_id,
            reason=reason[:512],
            metrics_snapshot=dict(metrics_snapshot or {}),
            decided_at=now or _sh.utcnow(),
        )
        await tx.put_inference_decision(decision)
        if next_seq > _MAX_INFERENCE_DECISIONS:
            await tx.delete_inference_decisions_before(deployment_id, sequence=next_seq - _MAX_INFERENCE_DECISIONS + 1)
        return decision
