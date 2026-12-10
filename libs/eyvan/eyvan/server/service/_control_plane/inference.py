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
from datetime import datetime, timedelta

from eyvan.assistant_knowledge import validate_elarge_document
from eyvan.assistant_knowledge.runtime import DEFAULT_LAUNCHER_FILENAME, build_easydel_setup
from eyvan.assistant_knowledge.security import scan_workflow_secrets
from eyvan.identity.inference_keys import (
    InferenceKeySealer,
    generate_inference_api_key,
    hash_inference_api_key,
    inference_api_key_prefix,
    validate_inference_api_key,
    verify_inference_api_key_digest,
)
from eyvan.records import (
    CoordinationKind,
    HostInterruptionNotice,
    IdempotencyRecord,
    InferenceAutoscalePolicy,
    InferenceCapacityPolicy,
    InferenceDecisionKind,
    InferenceDecisionRecord,
    InferenceDeploymentRecord,
    InferenceDeploymentState,
    InferenceDrainPolicy,
    InferenceEngineKind,
    InferenceEngineSpec,
    InferenceReplicaRecord,
    InferenceReplicaState,
    InferenceReplicaTelemetry,
    InferenceRouterPolicy,
    InterruptionKind,
    InterruptionSource,
    Permission,
    Principal,
    WorkloadRecord,
    WorkloadSetup,
    WorkloadState,
)
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service._control_plane.shared import (
    TERMINAL_WORKLOAD_STATES,
    AuthorizationError,
    ConflictError,
    InputError,
    NotFoundError,
    UnavailableError,
    _fingerprint,
    _scope,
    _validate_idempotency_key,
    utcnow,
)
from eyvan.server.service._inference_helpers import (
    build_coordinator_workload_definition,
    build_engine_launch_command,
    build_replica_workload_definition,
    can_manage_inference_deployment,
    can_view_inference_deployment,
    inference_audit_event,
    replica_endpoint_for_metrics,
    resolve_cell_head_ip,
    select_candidate_pools,
)
from eyvan.server.service._workflow_helpers import (
    can_view_workflow,
    validate_secret_mounts_policy,
)

_UNSET: tp.Any = object()
_MAX_INFERENCE_DECISIONS = 200
_MAX_TELEMETRY_HISTORY_POINTS = 360
_INFERENCE_CONTROLLER_PRINCIPAL = Principal(subject="system:inference-controller")


@dataclass(frozen=True, slots=True)
class InferenceDeploymentDetailView:
    """Consistent read snapshot of one deployment, its replicas, and recent audit decisions."""

    deployment: InferenceDeploymentRecord
    replicas: tuple[InferenceReplicaRecord, ...]
    decisions: tuple[InferenceDecisionRecord, ...]
    can_manage: bool


@dataclass(frozen=True, slots=True)
class InferenceRoutingSnapshot:
    """Zero-copy routing snapshot combining deployment, live replicas, and pinned cell IPs."""

    deployment: InferenceDeploymentRecord
    replicas: tuple[InferenceReplicaRecord, ...]
    cell_head_ips: dict[str, str]


class InferenceDeploymentsMixin:
    """Transactional CRUD, key sealing, interruption intake, and controller mutations."""

    inference_sealer: InferenceKeySealer | None = None

    def _cell_head_ip_cache(self) -> dict[str, str]:
        cache: dict[str, str] | None = getattr(self, "_observed_cell_head_ips", None)
        if cache is None:
            cache = {}
            self._observed_cell_head_ips = cache
        return cache

    def record_cell_head_ip(self, cell_id: str, head_ip: str) -> None:
        """Record the latest provider-observed worker head IP for ``cell_id`` in memory."""

        cleaned = head_ip.strip()
        if cell_id and cleaned:
            self._cell_head_ip_cache()[cell_id] = cleaned

    def clear_cell_head_ip(self, cell_id: str) -> None:
        """Drop a cached worker head IP once its backing cell is definitively gone."""

        self._cell_head_ip_cache().pop(cell_id, None)

    def get_cell_head_ip(self, cell_id: str) -> str | None:
        """Return the latest provider-observed worker head IP for ``cell_id``, if known."""

        return self._cell_head_ip_cache().get(cell_id)

    def _telemetry_history_store(self) -> dict[str, collections.deque[dict[str, tp.Any]]]:
        store: dict[str, collections.deque[dict[str, tp.Any]]] | None = getattr(
            self, "_inference_telemetry_history", None
        )
        if store is None:
            store = {}
            self._inference_telemetry_history = store
        return store

    def record_inference_telemetry_sample(self, deployment_id: str, sample: dict[str, tp.Any]) -> None:
        """Append one aggregate telemetry point to a deployment's in-memory history ring buffer."""

        if not deployment_id:
            return
        store = self._telemetry_history_store()
        buf = store.get(deployment_id)
        if buf is None:
            buf = collections.deque(maxlen=_MAX_TELEMETRY_HISTORY_POINTS)
            store[deployment_id] = buf
        buf.append(dict(sample))

    def get_inference_telemetry_history(self, deployment_id: str, *, limit: int = 120) -> list[dict[str, tp.Any]]:
        """Return up to ``limit`` most-recent aggregate telemetry points, oldest first."""

        buf = self._telemetry_history_store().get(deployment_id)
        if not buf or limit <= 0:
            return []
        if len(buf) <= limit:
            return list(buf)
        return list(buf)[-limit:]

    def _inference_sealer(self) -> InferenceKeySealer:
        if self.inference_sealer is None:
            raise UnavailableError("this plane has no server secret configured to protect inference deployment keys")
        return self.inference_sealer

    async def _hydrate_and_validate_engine_spec(
        self,
        tx: RepositorySession,
        principal: Principal,
        *,
        org_id: str,
        project_id: str,
        engine_spec: InferenceEngineSpec,
        capacity_policy: InferenceCapacityPolicy,
    ) -> InferenceEngineSpec:
        """Resolve optional linked ``workflow_id``, validate ``elarge_config``, and enforce secret hygiene."""

        resolved = engine_spec
        if resolved.workflow_id:
            workflow = await tx.get_workflow(resolved.workflow_id)
            if workflow is None or not can_view_workflow(self.authorizer, principal, workflow):  # type: ignore[attr-defined]
                raise NotFoundError(f"workflow {resolved.workflow_id!r} was not found")
            target_version = resolved.workflow_version or workflow.latest_version
            revision = await tx.get_workflow_revision(workflow.id, target_version)
            if revision is None:
                raise NotFoundError(f"workflow {workflow.id!r} revision {target_version} was not found")
            merged_env = {**revision.environment, **resolved.environment}
            merged_secrets = {**revision.secret_mounts, **resolved.secret_mounts}
            # Remove any env key that is now supplied as a secret mount so secret-mount contract holds.
            for secret_key in merged_secrets:
                merged_env.pop(secret_key, None)
            merged_payload = resolved.model_dump(mode="python")
            if resolved.elarge_config is None:
                merged_payload["elarge_config"] = dict(revision.elarge_config)
            if resolved.easydel_runtime is None:
                merged_payload["easydel_runtime"] = revision.runtime
            merged_payload["workflow_version"] = revision.version
            merged_payload["environment"] = merged_env
            merged_payload["secret_mounts"] = merged_secrets
            try:
                resolved = InferenceEngineSpec.model_validate(merged_payload)
            except ValueError as exc:
                raise InputError(f"invalid engine_spec hydrated from workflow {workflow.id!r}: {exc}") from exc

        if not resolved.model.strip():
            raise InputError(
                "inference engine model is required (supply engine_spec.model, "
                "elarge_config.config.model.name_or_path, or a workflow_id containing a model)"
            )

        if resolved.secret_mounts:
            policy = await tx.get_policy(org_id, project_id)
            validate_secret_mounts_policy(resolved.secret_mounts, policy)

        runtime_dict = resolved.easydel_runtime.model_dump(mode="json") if resolved.easydel_runtime is not None else None
        secret_findings = scan_workflow_secrets(
            elarge_config=resolved.elarge_config,
            environment=resolved.environment,
            runtime=runtime_dict,
        )
        if secret_findings:
            summary = "; ".join(f["message"] for f in secret_findings[:3])
            raise InputError(f"secret literals detected in inference configuration: {summary}")

        if resolved.elarge_config is not None:
            doc_to_validate = dict(resolved.elarge_config)
            if not doc_to_validate.get("actions"):
                doc_to_validate["actions"] = ["serve"]
            validation = validate_elarge_document(
                doc_to_validate,
                runtime=runtime_dict,
                hardware={"shape": capacity_policy.shape, "pods": capacity_policy.pods},
                environment=resolved.environment,
                secret_mounts=resolved.secret_mounts,
            )
            if not validation["valid"]:
                msgs = "; ".join(
                    f"{err.get('path') or 'elarge_config'}: {err.get('message', 'invalid')}"
                    for err in validation.get("errors", [])[:4]
                )
                raise InputError(f"invalid eLarge config: {msgs or 'validation failed'}")

        return resolved

    async def create_inference_deployment(
        self,
        principal: Principal,
        *,
        org_id: str,
        project_id: str,
        slug: str,
        name: str,
        engine_spec: InferenceEngineSpec,
        capacity_policy: InferenceCapacityPolicy,
        drain_policy: InferenceDrainPolicy | None = None,
        autoscale_policy: InferenceAutoscalePolicy | None = None,
        router_policy: InferenceRouterPolicy | None = None,
        description: str = "",
        api_key: str | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[InferenceDeploymentRecord, str | None, bool]:
        """Create one managed inference deployment with a sealed shared API key.

        Returns ``(deployment, plaintext_api_key, replayed)``. ``plaintext_api_key``
        is returned on creation (and ``None`` on an idempotent replay).
        """

        self.authorizer.require(  # type: ignore[attr-defined]
            principal, Permission.SUBMIT, org_id=org_id, project_id=project_id
        )
        sealer = self._inference_sealer()
        clean_slug = slug.strip().lower()
        clean_name = name.strip()
        if not clean_name:
            raise InputError("inference deployment name must not be empty")
        drain = drain_policy or InferenceDrainPolicy()
        autoscale = autoscale_policy or InferenceAutoscalePolicy()
        router = router_policy or InferenceRouterPolicy()

        try:
            raw_key = validate_inference_api_key(api_key) if api_key is not None else generate_inference_api_key()
        except ValueError as exc:
            raise InputError(str(exc)) from exc
        if engine_spec.engine is InferenceEngineKind.ESURGE and len(raw_key) < 16:
            raise InputError("eSurge inference API keys must be at least 16 characters")
        key_sha = hash_inference_api_key(raw_key)
        key_prefix = inference_api_key_prefix(raw_key)

        idem_key = _validate_idempotency_key(idempotency_key or f"inf-create:{clean_slug}:{secrets.token_hex(8)}")
        scope = _scope(org_id, project_id)
        fingerprint = _fingerprint(
            {
                "slug": clean_slug,
                "name": clean_name,
                "engine_spec": engine_spec.model_dump(mode="json"),
                "capacity_policy": capacity_policy.model_dump(mode="json"),
                "drain_policy": drain.model_dump(mode="json"),
                "autoscale_policy": autoscale.model_dump(mode="json"),
                "router_policy": router.model_dump(mode="json"),
            }
        )

        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            await self._require_registered_scope(tx, org_id, project_id)  # type: ignore[attr-defined]
            existing_idem = await self._idempotent_resource(  # type: ignore[attr-defined]
                tx, scope, "inference.create", idem_key, fingerprint
            )
            if existing_idem is not None:
                replayed = await tx.get_inference_deployment(existing_idem.resource_id)
                if replayed is None:
                    raise ConflictError("idempotency record points to a missing inference deployment")
                return replayed, None, True

            by_slug = await tx.get_inference_deployment_by_slug(org_id, project_id, clean_slug)
            if by_slug is not None and by_slug.state is not InferenceDeploymentState.DELETED:
                raise ConflictError(f"inference deployment slug {clean_slug!r} already exists in {org_id}/{project_id}")
            by_key = await tx.get_inference_deployment_by_api_key_sha256(key_sha)
            if by_key is not None:
                raise ConflictError("this inference API key is already assigned to another deployment")

            hydrated_engine = await self._hydrate_and_validate_engine_spec(
                tx,
                principal,
                org_id=org_id,
                project_id=project_id,
                engine_spec=engine_spec,
                capacity_policy=capacity_policy,
            )

            deployment_id = f"inf_{secrets.token_hex(8)}"
            sealed_key = sealer.seal(deployment_id, raw_key)
            now = utcnow()
            coord_spec = build_coordinator_workload_definition(
                deployment_id=deployment_id,
                slug=clean_slug,
                engine_spec=hydrated_engine,
                capacity_policy_shape=capacity_policy.shape,
                capacity_class=capacity_policy.capacity_class,
                revision=1,
            )
            coordinator, _ = await self._store_workload(  # type: ignore[attr-defined]
                tx,
                principal,
                org_id=org_id,
                project_id=project_id,
                spec=coord_spec,
                scope=scope,
                operation="inference.coordinator.create",
                key=f"{idem_key}:coord",
                fingerprint=_fingerprint(coord_spec),
                schedulable=False,
                coordination_kind=CoordinationKind.SERVICE,
            )

            desired = autoscale.target_replicas
            initial_state = InferenceDeploymentState.SCALED_TO_ZERO if desired == 0 else InferenceDeploymentState.ACTIVE
            deployment = InferenceDeploymentRecord(
                id=deployment_id,
                slug=clean_slug,
                name=clean_name,
                description=description.strip(),
                org_id=org_id,
                project_id=project_id,
                owner=principal.subject,
                coordinator_workload_id=coordinator.id,
                state=initial_state,
                desired_replicas=desired,
                revision=1,
                engine_spec=hydrated_engine,
                capacity_policy=capacity_policy,
                drain_policy=drain,
                autoscale_policy=autoscale,
                router_policy=router,
                api_key_sealed=sealed_key,
                api_key_sha256=key_sha,
                api_key_prefix=key_prefix,
                api_key_rotated_at=now,
                created_at=now,
                updated_at=now,
            )
            await tx.put_inference_deployment(deployment)
            await tx.append_event(
                inference_audit_event(
                    actor=principal.subject,
                    deployment=deployment,
                    action="inference_deployment.created",
                    new_state=deployment.state.value,
                )
            )
            await tx.put_idempotency(
                IdempotencyRecord(
                    scope=scope,
                    operation="inference.create",
                    key=idem_key,
                    fingerprint=fingerprint,
                    resource_type="inference_deployment",
                    resource_id=deployment.id,
                    created_at=now,
                )
            )
            return deployment, raw_key, False

    async def list_inference_deployments(
        self,
        principal: Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        state: InferenceDeploymentState | None = None,
    ) -> list[InferenceDeploymentRecord]:
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            items = await tx.list_inference_deployments(org_id=org_id, project_id=project_id, state=state)
        return [
            dep
            for dep in items
            if dep.state is not InferenceDeploymentState.DELETED
            and can_view_inference_deployment(self.authorizer, principal, dep)  # type: ignore[attr-defined]
        ]

    async def get_inference_deployment(
        self,
        principal: Principal,
        deployment_id: str,
    ) -> InferenceDeploymentRecord:
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            deployment = await tx.get_inference_deployment(deployment_id)
        if deployment is None or deployment.state is InferenceDeploymentState.DELETED:
            raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
        if not can_view_inference_deployment(self.authorizer, principal, deployment):  # type: ignore[attr-defined]
            raise AuthorizationError(f"{principal.subject!r} may not view inference deployment {deployment_id!r}")
        return deployment

    async def get_inference_deployment_detail(
        self,
        principal: Principal,
        deployment_id: str,
        *,
        decisions_limit: int = 50,
    ) -> InferenceDeploymentDetailView:
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            deployment = await tx.get_inference_deployment(deployment_id)
            if deployment is None or deployment.state is InferenceDeploymentState.DELETED:
                raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
            if not can_view_inference_deployment(self.authorizer, principal, deployment):  # type: ignore[attr-defined]
                raise AuthorizationError(f"{principal.subject!r} may not view inference deployment {deployment_id!r}")
            replicas = await tx.list_inference_replicas(deployment.id)
            decisions = await tx.list_inference_decisions(deployment.id, limit=decisions_limit)
        return InferenceDeploymentDetailView(
            deployment=deployment,
            replicas=tuple(replicas),
            decisions=tuple(decisions),
            can_manage=can_manage_inference_deployment(
                self.authorizer,
                principal,
                deployment,  # type: ignore[attr-defined]
            ),
        )

    async def update_inference_deployment(
        self,
        principal: Principal,
        deployment_id: str,
        *,
        name: str | object = _UNSET,
        description: str | object = _UNSET,
        engine_spec: InferenceEngineSpec | object = _UNSET,
        capacity_policy: InferenceCapacityPolicy | object = _UNSET,
        drain_policy: InferenceDrainPolicy | object = _UNSET,
        autoscale_policy: InferenceAutoscalePolicy | object = _UNSET,
        router_policy: InferenceRouterPolicy | object = _UNSET,
    ) -> InferenceDeploymentRecord:
        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            current = await tx.get_inference_deployment(deployment_id)
            if current is None or current.state is InferenceDeploymentState.DELETED:
                raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
            if not can_manage_inference_deployment(self.authorizer, principal, current):  # type: ignore[attr-defined]
                raise AuthorizationError(f"{principal.subject!r} may not update inference deployment {deployment_id!r}")
            if current.state is InferenceDeploymentState.DELETING:
                raise ConflictError(f"inference deployment {deployment_id!r} is deleting")

            updates: dict[str, tp.Any] = {}
            bump_revision = False
            if name is not _UNSET:
                if not isinstance(name, str) or not name.strip():
                    raise InputError("inference deployment name must be a non-empty string")
                updates["name"] = name.strip()
            if description is not _UNSET and isinstance(description, str):
                updates["description"] = description.strip()
            effective_capacity = (
                capacity_policy if isinstance(capacity_policy, InferenceCapacityPolicy) else current.capacity_policy
            )
            if engine_spec is not _UNSET and isinstance(engine_spec, InferenceEngineSpec):
                hydrated_engine = await self._hydrate_and_validate_engine_spec(
                    tx,
                    principal,
                    org_id=current.org_id,
                    project_id=current.project_id,
                    engine_spec=engine_spec,
                    capacity_policy=effective_capacity,
                )
                if hydrated_engine != current.engine_spec:
                    updates["engine_spec"] = hydrated_engine
                    bump_revision = True
            if capacity_policy is not _UNSET and isinstance(capacity_policy, InferenceCapacityPolicy):
                if capacity_policy != current.capacity_policy:
                    updates["capacity_policy"] = capacity_policy
                    bump_revision = True
            if drain_policy is not _UNSET and isinstance(drain_policy, InferenceDrainPolicy):
                updates["drain_policy"] = drain_policy
            if autoscale_policy is not _UNSET and isinstance(autoscale_policy, InferenceAutoscalePolicy):
                updates["autoscale_policy"] = autoscale_policy
                clamped = min(
                    max(current.desired_replicas, autoscale_policy.min_replicas),
                    autoscale_policy.max_replicas,
                )
                if clamped != current.desired_replicas:
                    updates["desired_replicas"] = clamped
            if router_policy is not _UNSET and isinstance(router_policy, InferenceRouterPolicy):
                updates["router_policy"] = router_policy
            if bump_revision:
                updates["revision"] = current.revision + 1
            if not updates:
                return current
            updates["updated_at"] = max(utcnow(), current.updated_at + timedelta(microseconds=1))
            updated = current.model_copy(update=updates)
            await tx.put_inference_deployment(updated)
            await tx.append_event(
                inference_audit_event(
                    actor=principal.subject,
                    deployment=updated,
                    action="inference_deployment.updated",
                    previous_state=current.state.value,
                    new_state=updated.state.value,
                )
            )
            return updated

    async def scale_inference_deployment(
        self,
        principal: Principal,
        deployment_id: str,
        *,
        desired_replicas: int,
        min_replicas: int | None = None,
        max_replicas: int | None = None,
    ) -> InferenceDeploymentRecord:
        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            current = await tx.get_inference_deployment(deployment_id)
            if current is None or current.state is InferenceDeploymentState.DELETED:
                raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
            if not can_manage_inference_deployment(self.authorizer, principal, current):  # type: ignore[attr-defined]
                raise AuthorizationError(f"{principal.subject!r} may not scale inference deployment {deployment_id!r}")
            if current.state is InferenceDeploymentState.DELETING:
                raise ConflictError(f"inference deployment {deployment_id!r} is deleting")

            new_min = current.autoscale_policy.min_replicas if min_replicas is None else min_replicas
            new_max = current.autoscale_policy.max_replicas if max_replicas is None else max_replicas
            if desired_replicas < 0 or new_min < 0 or new_max < 1 or new_min > new_max:
                raise InputError("invalid inference replica bounds")
            if desired_replicas < new_min or desired_replicas > new_max:
                raise InputError(f"desired_replicas={desired_replicas} must be within [{new_min}, {new_max}]")
            new_autoscale = current.autoscale_policy.model_copy(
                update={
                    "min_replicas": new_min,
                    "max_replicas": new_max,
                    "target_replicas": desired_replicas,
                }
            )
            new_state = current.state
            if current.state is InferenceDeploymentState.SCALED_TO_ZERO and desired_replicas > 0:
                new_state = InferenceDeploymentState.ACTIVE
            elif current.state is InferenceDeploymentState.ACTIVE and desired_replicas == 0:
                new_state = InferenceDeploymentState.SCALED_TO_ZERO

            now = max(utcnow(), current.updated_at + timedelta(microseconds=1))
            updated = current.model_copy(
                update={
                    "desired_replicas": desired_replicas,
                    "autoscale_policy": new_autoscale,
                    "state": new_state,
                    "updated_at": now,
                }
            )
            await tx.put_inference_deployment(updated)
            kind = (
                InferenceDecisionKind.SCALE_TO_ZERO
                if desired_replicas == 0
                else (
                    InferenceDecisionKind.SCALE_OUT
                    if desired_replicas >= current.desired_replicas
                    else InferenceDecisionKind.SCALE_IN
                )
            )
            await self._append_decision_in_tx(
                tx,
                deployment_id=updated.id,
                kind=kind,
                from_replicas=current.desired_replicas,
                to_replicas=desired_replicas,
                reason=f"operator {principal.subject} scaled deployment to {desired_replicas} replicas",
                now=now,
            )
            await tx.append_event(
                inference_audit_event(
                    actor=principal.subject,
                    deployment=updated,
                    action="inference_deployment.scaled",
                    previous_state=current.state.value,
                    new_state=updated.state.value,
                    payload={"from_replicas": current.desired_replicas, "to_replicas": desired_replicas},
                )
            )
            return updated

    async def pause_inference_deployment(self, principal: Principal, deployment_id: str) -> InferenceDeploymentRecord:
        return await self._set_deployment_paused(principal, deployment_id, paused=True)

    async def resume_inference_deployment(self, principal: Principal, deployment_id: str) -> InferenceDeploymentRecord:
        return await self._set_deployment_paused(principal, deployment_id, paused=False)

    async def _set_deployment_paused(
        self, principal: Principal, deployment_id: str, *, paused: bool
    ) -> InferenceDeploymentRecord:
        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            current = await tx.get_inference_deployment(deployment_id)
            if current is None or current.state is InferenceDeploymentState.DELETED:
                raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
            if not can_manage_inference_deployment(self.authorizer, principal, current):  # type: ignore[attr-defined]
                raise AuthorizationError(f"{principal.subject!r} may not modify inference deployment {deployment_id!r}")
            if current.state is InferenceDeploymentState.DELETING:
                raise ConflictError(f"inference deployment {deployment_id!r} is deleting")
            target = (
                InferenceDeploymentState.PAUSED
                if paused
                else (
                    InferenceDeploymentState.SCALED_TO_ZERO
                    if current.desired_replicas == 0
                    else InferenceDeploymentState.ACTIVE
                )
            )
            if current.state is target:
                return current
            now = max(utcnow(), current.updated_at + timedelta(microseconds=1))
            updated = current.model_copy(update={"state": target, "updated_at": now})
            await tx.put_inference_deployment(updated)
            await tx.append_event(
                inference_audit_event(
                    actor=principal.subject,
                    deployment=updated,
                    action="inference_deployment.paused" if paused else "inference_deployment.resumed",
                    previous_state=current.state.value,
                    new_state=target.value,
                )
            )
            return updated

    async def delete_inference_deployment(self, principal: Principal, deployment_id: str) -> None:
        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            current = await tx.get_inference_deployment(deployment_id)
            if current is None or current.state is InferenceDeploymentState.DELETED:
                raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
            if not can_manage_inference_deployment(self.authorizer, principal, current):  # type: ignore[attr-defined]
                raise AuthorizationError(f"{principal.subject!r} may not delete inference deployment {deployment_id!r}")

            coordinator = await tx.get_workload(current.coordinator_workload_id)
            if coordinator is not None and coordinator.state not in TERMINAL_WORKLOAD_STATES:
                await self._cancel_one(  # type: ignore[attr-defined]
                    tx, principal, coordinator, "inference_deployment.coordinator_cancelled"
                )
            children = await tx.list_child_workloads(current.coordinator_workload_id)
            for child in children:
                if child.state not in TERMINAL_WORKLOAD_STATES and child.state is not WorkloadState.CANCELLING:
                    await self._cancel_one(  # type: ignore[attr-defined]
                        tx, principal, child, "inference_deployment.replica_cancelled"
                    )
            await tx.append_event(
                inference_audit_event(
                    actor=principal.subject,
                    deployment=current,
                    action="inference_deployment.deleted",
                    previous_state=current.state.value,
                    new_state=InferenceDeploymentState.DELETED.value,
                )
            )
            await tx.delete_inference_deployment(deployment_id)
            self._telemetry_history_store().pop(deployment_id, None)

    async def reveal_inference_api_key(self, principal: Principal, deployment_id: str) -> tuple[str, str]:
        """Decrypt and return ``(plaintext_api_key, api_key_prefix)`` with audit trail."""

        sealer = self._inference_sealer()
        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            deployment = await tx.get_inference_deployment(deployment_id)
            if deployment is None or deployment.state is InferenceDeploymentState.DELETED:
                raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
            if not can_manage_inference_deployment(self.authorizer, principal, deployment):  # type: ignore[attr-defined]
                raise AuthorizationError(
                    f"{principal.subject!r} may not reveal the API key for inference deployment {deployment_id!r}"
                )
            plaintext = sealer.open(deployment.id, deployment.api_key_sealed)
            await tx.append_event(
                inference_audit_event(
                    actor=principal.subject,
                    deployment=deployment,
                    action="inference_deployment.api_key_revealed",
                    payload={"api_key_prefix": deployment.api_key_prefix},
                )
            )
            return plaintext, deployment.api_key_prefix

    async def rotate_inference_api_key(
        self,
        principal: Principal,
        deployment_id: str,
        *,
        new_api_key: str | None = None,
    ) -> tuple[InferenceDeploymentRecord, str]:
        """Mint (or accept) a new shared deployment API key and seal it atomically."""

        sealer = self._inference_sealer()
        try:
            raw_key = (
                validate_inference_api_key(new_api_key) if new_api_key is not None else generate_inference_api_key()
            )
        except ValueError as exc:
            raise InputError(str(exc)) from exc
        key_sha = hash_inference_api_key(raw_key)
        key_prefix = inference_api_key_prefix(raw_key)

        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            current = await tx.get_inference_deployment(deployment_id)
            if current is None or current.state is InferenceDeploymentState.DELETED:
                raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
            if current.engine_spec.engine is InferenceEngineKind.ESURGE and len(raw_key) < 16:
                raise InputError("eSurge inference API keys must be at least 16 characters")
            if not can_manage_inference_deployment(self.authorizer, principal, current):  # type: ignore[attr-defined]
                raise AuthorizationError(
                    f"{principal.subject!r} may not rotate the API key for inference deployment {deployment_id!r}"
                )
            collision = await tx.get_inference_deployment_by_api_key_sha256(key_sha)
            if collision is not None and collision.id != current.id:
                raise ConflictError("this inference API key is already assigned to another deployment")
            now = max(utcnow(), current.updated_at + timedelta(microseconds=1))
            updated = current.model_copy(
                update={
                    "api_key_sealed": sealer.seal(current.id, raw_key),
                    "api_key_sha256": key_sha,
                    "api_key_prefix": key_prefix,
                    "api_key_rotated_at": now,
                    "revision": current.revision + 1,
                    "updated_at": now,
                }
            )
            await tx.put_inference_deployment(updated)
            await tx.append_event(
                inference_audit_event(
                    actor=principal.subject,
                    deployment=updated,
                    action="inference_deployment.api_key_rotated",
                    payload={"api_key_prefix": key_prefix},
                )
            )
            return updated, raw_key

    async def drain_inference_replica(
        self,
        principal: Principal,
        deployment_id: str,
        replica_id: str,
        *,
        reason: str = "operator requested graceful drain",
    ) -> InferenceReplicaRecord:
        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            deployment = await tx.get_inference_deployment(deployment_id)
            if deployment is None or deployment.state is InferenceDeploymentState.DELETED:
                raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
            if not can_manage_inference_deployment(self.authorizer, principal, deployment):  # type: ignore[attr-defined]
                raise AuthorizationError(f"{principal.subject!r} may not drain replicas of {deployment_id!r}")
            replica = await tx.get_inference_replica(replica_id)
            if replica is None or replica.deployment_id != deployment_id:
                raise NotFoundError(f"inference replica {replica_id!r} was not found in {deployment_id!r}")
            now = utcnow()
            notice = HostInterruptionNotice(
                kind=InterruptionKind.OPERATOR_DRAIN,
                source=InterruptionSource.OPERATOR,
                detected_at=now,
                notice_window_s=0,
                detail=reason[:512],
            )
            updated = replica.model_copy(
                update={
                    "interruption_notice": notice,
                    "updated_at": max(now, replica.updated_at + timedelta(microseconds=1)),
                }
            )
            await tx.put_inference_replica(updated)
            await tx.append_event(
                inference_audit_event(
                    actor=principal.subject,
                    deployment=deployment,
                    action="inference_replica.drain_requested",
                    payload={"replica_id": replica_id, "reason": reason[:200]},
                )
            )
            return updated

    async def list_inference_decisions(
        self,
        principal: Principal,
        deployment_id: str,
        *,
        limit: int = 50,
    ) -> list[InferenceDecisionRecord]:
        await self.get_inference_deployment(principal, deployment_id)
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            return await tx.list_inference_decisions(deployment_id, limit=limit)

    # ------------------------------------------------------------------ Data-plane & worker-token operations

    async def resolve_inference_deployment_by_api_key(self, presented_key: str) -> InferenceDeploymentRecord | None:
        if not presented_key:
            return None
        digest = hash_inference_api_key(presented_key)
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            deployment = await tx.get_inference_deployment_by_api_key_sha256(digest)
        if deployment is None or deployment.state in {
            InferenceDeploymentState.DELETED,
            InferenceDeploymentState.DELETING,
        }:
            return None
        if not verify_inference_api_key_digest(presented_key, deployment.api_key_sha256):
            return None
        return deployment

    async def resolve_inference_deployment_for_routing(
        self,
        *,
        deployment_ref: str | None = None,
        model: str | None = None,
        org_id: str | None = None,
        project_id: str | None = None,
    ) -> InferenceDeploymentRecord | None:
        """Resolve which deployment should handle an OpenAI/Anthropic request."""

        routable_states = frozenset({InferenceDeploymentState.ACTIVE, InferenceDeploymentState.SCALED_TO_ZERO})
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            if deployment_ref:
                direct = await tx.get_inference_deployment(deployment_ref)
                if direct is not None and direct.state in routable_states:
                    return direct
                if org_id and project_id:
                    by_slug = await tx.get_inference_deployment_by_slug(org_id, project_id, deployment_ref)
                    if by_slug is not None and by_slug.state in routable_states:
                        return by_slug
                candidates = await tx.list_inference_deployments(
                    org_id=org_id, project_id=project_id, states=routable_states
                )
                for dep in candidates:
                    if dep.slug == deployment_ref:
                        return dep
                return None

            candidates = await tx.list_inference_deployments(
                org_id=org_id, project_id=project_id, states=routable_states
            )
            if model:
                for dep in candidates:
                    if dep.engine_spec.matches_model(model):
                        return dep
            elif len(candidates) == 1:
                return candidates[0]
            return None

    async def list_routable_inference_deployments(
        self,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
    ) -> list[InferenceDeploymentRecord]:
        routable_states = frozenset({InferenceDeploymentState.ACTIVE, InferenceDeploymentState.SCALED_TO_ZERO})
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            return await tx.list_inference_deployments(org_id=org_id, project_id=project_id, states=routable_states)

    async def get_inference_routing_snapshot(self, deployment_id: str) -> InferenceRoutingSnapshot | None:
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            deployment = await tx.get_inference_deployment(deployment_id)
            if deployment is None or deployment.state is InferenceDeploymentState.DELETED:
                return None
            replicas = await tx.list_inference_replicas(deployment.id)
            cell_ips: dict[str, str] = {}
            for replica in replicas:
                if replica.cell_id and replica.cell_id not in cell_ips:
                    observed_ip = self.get_cell_head_ip(replica.cell_id)
                    cell = await tx.get_cell(replica.cell_id)
                    if cell is not None:
                        head_ip = resolve_cell_head_ip(cell, observed_head_ip=observed_ip)
                        if head_ip:
                            cell_ips[replica.cell_id] = head_ip
                    elif observed_ip:
                        cell_ips[replica.cell_id] = observed_ip
        return InferenceRoutingSnapshot(
            deployment=deployment,
            replicas=tuple(replicas),
            cell_head_ips=cell_ips,
        )

    async def get_replica_runtime_config(self, *, workload: WorkloadRecord) -> dict[str, tp.Any]:
        """Deliver decrypted engine launch command & shared API key to an authenticated replica."""

        if workload.state in TERMINAL_WORKLOAD_STATES:
            raise ConflictError(f"replica workload {workload.id!r} is terminal ({workload.state.value})")
        sealer = self._inference_sealer()
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            replica = await tx.get_inference_replica(workload.id)
            if replica is None:
                raise NotFoundError(f"workload {workload.id!r} is not an inference replica")
            deployment = await tx.get_inference_deployment(replica.deployment_id)
            if deployment is None or deployment.state in {
                InferenceDeploymentState.DELETED,
                InferenceDeploymentState.DELETING,
            }:
                raise NotFoundError(f"inference deployment {replica.deployment_id!r} is no longer active")
            current_wl = await tx.get_workload(workload.id)
            if current_wl is None or current_wl.generation != workload.generation:
                raise ConflictError(f"replica workload {workload.id!r} token generation is stale")

        api_key = sealer.open(deployment.id, deployment.api_key_sealed)
        command, env, files = build_engine_launch_command(deployment.engine_spec, api_key=api_key)
        payload: dict[str, tp.Any] = {
            "deployment_id": deployment.id,
            "slug": deployment.slug,
            "replica_id": replica.replica_id,
            "engine": deployment.engine_spec.engine.value,
            "command": command,
            "env": env,
            "files": files,
            "port": deployment.engine_spec.port,
            "health_path": deployment.engine_spec.health_path,
            "metrics_path": deployment.engine_spec.metrics_path,
            "metrics_port": deployment.engine_spec.metrics_port,
            "api_key": api_key,
        }
        if DEFAULT_LAUNCHER_FILENAME in files:
            payload["cwd"] = "{config_dir}"
        return payload

    async def open_inference_deployment_key_internal(self, deployment_id: str) -> str:
        """Open a deployment's sealed shared key for trusted internal router/scraper calls."""

        sealer = self._inference_sealer()
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            deployment = await tx.get_inference_deployment(deployment_id)
            if deployment is None:
                raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
        return sealer.open(deployment.id, deployment.api_key_sealed)

    async def record_replica_interruption(
        self,
        *,
        replica_id: str,
        notice: HostInterruptionNotice,
        expected_cell_id: str | None = None,
        expected_workload_generation: int | None = None,
    ) -> InferenceReplicaRecord:
        """Record an interruption/maintenance notice from a worker watcher or provider poll."""

        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            replica = await tx.get_inference_replica(replica_id)
            if replica is None:
                raise NotFoundError(f"inference replica {replica_id!r} was not found")
            if replica.state in {InferenceReplicaState.REPLACING, InferenceReplicaState.TERMINATED}:
                return replica
            if expected_cell_id is not None and replica.cell_id != expected_cell_id:
                return replica
            if expected_workload_generation is not None:
                if replica.workload_generation > expected_workload_generation:
                    return replica
                workload = await tx.get_workload(replica_id)
                if workload is not None and workload.generation != expected_workload_generation:
                    return replica
            existing = replica.interruption_notice
            # Keep the more urgent notice (shorter notice_window_s or spot_preemption over maintenance).
            if existing is not None:
                existing_w = existing.notice_window_s if existing.notice_window_s is not None else 10**9
                new_w = notice.notice_window_s if notice.notice_window_s is not None else 10**9
                if (
                    existing.kind is InterruptionKind.SPOT_PREEMPTION
                    and notice.kind is not InterruptionKind.SPOT_PREEMPTION
                ):
                    return replica
                if new_w >= existing_w and existing.kind is notice.kind:
                    return replica
            now = max(utcnow(), replica.updated_at + timedelta(microseconds=1))
            updated = replica.model_copy(update={"interruption_notice": notice, "updated_at": now})
            await tx.put_inference_replica(updated)
            deployment = await tx.get_inference_deployment(replica.deployment_id)
            if deployment is not None:
                await tx.append_event(
                    inference_audit_event(
                        actor=f"interruption:{notice.source.value}",
                        deployment=deployment,
                        action="inference_replica.interruption_detected",
                        payload={
                            "replica_id": replica.replica_id,
                            "kind": notice.kind.value,
                            "source": notice.source.value,
                            "notice_window_s": notice.notice_window_s,
                            "detail": notice.detail,
                        },
                    )
                )
            return updated

    async def touch_inference_deployment_request(
        self,
        deployment_id: str,
        *,
        now: datetime | None = None,
    ) -> None:
        timestamp = now or utcnow()
        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            current = await tx.get_inference_deployment(deployment_id)
            if current is None or current.state is InferenceDeploymentState.DELETED:
                return
            if current.last_request_at is not None and (timestamp - current.last_request_at).total_seconds() < 5.0:
                return
            updated = current.model_copy(update={"last_request_at": timestamp})
            await tx.put_inference_deployment(updated)

    async def wake_inference_deployment_from_zero(self, deployment_id: str) -> InferenceDeploymentRecord:
        """Atomically wake a ``SCALED_TO_ZERO`` deployment to at least 1 replica."""

        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            current = await tx.get_inference_deployment(deployment_id)
            if current is None or current.state is InferenceDeploymentState.DELETED:
                raise NotFoundError(f"inference deployment {deployment_id!r} was not found")
            now = max(utcnow(), current.updated_at + timedelta(microseconds=1))
            if current.state is not InferenceDeploymentState.SCALED_TO_ZERO and current.desired_replicas > 0:
                if current.last_request_at is None or (now - current.last_request_at).total_seconds() >= 1.0:
                    touched = current.model_copy(update={"last_request_at": now})
                    await tx.put_inference_deployment(touched)
                    return touched
                return current
            wake_target = min(current.autoscale_policy.max_replicas, max(1, current.autoscale_policy.min_replicas))
            updated = current.model_copy(
                update={
                    "state": InferenceDeploymentState.ACTIVE,
                    "desired_replicas": wake_target,
                    "last_request_at": now,
                    "updated_at": now,
                }
            )
            await tx.put_inference_deployment(updated)
            await self._append_decision_in_tx(
                tx,
                deployment_id=updated.id,
                kind=InferenceDecisionKind.WAKE_FROM_ZERO,
                from_replicas=0,
                to_replicas=wake_target,
                reason="incoming inference request woke scaled-to-zero deployment",
                now=now,
            )
            return updated

    # ------------------------------------------------------------------ Controller-facing transactions

    async def list_inference_deployments_for_controller(self) -> list[InferenceDeploymentRecord]:
        async with self._read_session() as tx:  # type: ignore[attr-defined]
            return await tx.list_inference_deployments(
                states=frozenset(
                    {
                        InferenceDeploymentState.ACTIVE,
                        InferenceDeploymentState.PAUSED,
                        InferenceDeploymentState.SCALED_TO_ZERO,
                        InferenceDeploymentState.DELETING,
                    }
                )
            )

    async def spawn_inference_replica(
        self,
        deployment_id: str,
        *,
        is_surge: bool = False,
        replacing_replica_id: str | None = None,
        reason: str = "reconcile",
    ) -> InferenceReplicaRecord | None:
        """Admit a new child replica workload and its durable ``InferenceReplicaRecord``."""

        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            deployment = await tx.get_inference_deployment(deployment_id)
            if deployment is None or deployment.state in {
                InferenceDeploymentState.DELETED,
                InferenceDeploymentState.DELETING,
                InferenceDeploymentState.PAUSED,
            }:
                return None
            coordinator = await tx.get_workload(deployment.coordinator_workload_id)
            if coordinator is None or coordinator.state in TERMINAL_WORKLOAD_STATES:
                return None

            pools = await tx.list_capacity_pools()
            candidates = select_candidate_pools(pools, deployment)
            token = secrets.token_hex(4)
            replica_name = f"inf-{deployment.slug}-r{deployment.revision}-{token}"
            replica_setup: WorkloadSetup | None = None
            extra_deps: tuple[str, ...] = ()
            workspace: str | None = None
            if deployment.engine_spec.easydel_runtime is not None:
                raw_setup, _setup_summary = build_easydel_setup(
                    deployment.engine_spec.easydel_runtime.model_dump(mode="json"),
                    hardware={
                        "shape": deployment.capacity_policy.shape,
                        "pods": deployment.capacity_policy.pods,
                    },
                    resolve_refs=False,
                    resolve_dns=False,
                )
                if raw_setup is not None:
                    replica_setup = WorkloadSetup.model_validate(raw_setup)
                extra_deps = deployment.engine_spec.easydel_runtime.extra_dependencies
                workspace = deployment.engine_spec.easydel_runtime.workspace
            spec = build_replica_workload_definition(
                deployment,
                candidate_pools=candidates,
                replica_name=replica_name,
                is_surge=is_surge,
                setup=replica_setup,
                extra_dependencies=extra_deps,
                workspace=workspace,
            )
            child, _ = await self._store_workload(  # type: ignore[attr-defined]
                tx,
                _INFERENCE_CONTROLLER_PRINCIPAL,
                org_id=deployment.org_id,
                project_id=deployment.project_id,
                spec=spec,
                scope=_scope(deployment.org_id, deployment.project_id),
                operation="inference.replica.create",
                key=f"{deployment.id}:{deployment.revision}:{token}",
                fingerprint=_fingerprint(spec),
                parent_workload_id=coordinator.id,
                expected_parent_generation=coordinator.generation,
                created_by=deployment.owner,
            )
            now = utcnow()
            replica = InferenceReplicaRecord(
                deployment_id=deployment.id,
                replica_id=child.id,
                deployment_revision=deployment.revision,
                workload_generation=child.generation,
                state=InferenceReplicaState.PROVISIONING,
                is_surge=is_surge,
                replacing_replica_id=replacing_replica_id,
                created_at=now,
                updated_at=now,
            )
            await tx.put_inference_replica(replica)

            if replacing_replica_id is not None:
                old_replica = await tx.get_inference_replica(replacing_replica_id)
                if old_replica is not None and old_replica.replaced_by_replica_id is None:
                    await tx.put_inference_replica(
                        old_replica.model_copy(
                            update={
                                "replaced_by_replica_id": replica.replica_id,
                                "updated_at": max(now, old_replica.updated_at + timedelta(microseconds=1)),
                            }
                        )
                    )
            await tx.append_event(
                inference_audit_event(
                    actor=_INFERENCE_CONTROLLER_PRINCIPAL.subject,
                    deployment=deployment,
                    action="inference_replica.spawned",
                    payload={
                        "replica_id": replica.replica_id,
                        "is_surge": is_surge,
                        "replacing_replica_id": replacing_replica_id,
                        "reason": reason[:200],
                    },
                )
            )
            return replica

    async def apply_inference_replica_update(
        self,
        replica_id: str,
        *,
        state: InferenceReplicaState | object = _UNSET,
        workload_generation: int | object = _UNSET,
        cell_id: str | None | object = _UNSET,
        zone: str | None | object = _UNSET,
        endpoint_url: str | None | object = _UNSET,
        metrics_url: str | None | object = _UNSET,
        telemetry: InferenceReplicaTelemetry | object = _UNSET,
        interruption_notice: HostInterruptionNotice | None | object = _UNSET,
        soft_overlap_until: datetime | None | object = _UNSET,
        drain_started_at: datetime | None | object = _UNSET,
        drain_deadline_at: datetime | None | object = _UNSET,
        replaced_by_replica_id: str | None | object = _UNSET,
        replacing_replica_id: str | None | object = _UNSET,
        is_surge: bool | object = _UNSET,
        ready_at: datetime | None | object = _UNSET,
        cancel_workload: bool = False,
        expected_cell_id: str | None | object = _UNSET,
        expected_endpoint_url: str | None | object = _UNSET,
        expected_workload_generation: int | None = None,
        expected_states: frozenset[InferenceReplicaState] | None = None,
    ) -> InferenceReplicaRecord | None:
        """Atomically update one replica record and optionally cancel its backing workload."""

        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            current = await tx.get_inference_replica(replica_id)
            if current is None:
                return None
            if expected_cell_id is not _UNSET and current.cell_id != expected_cell_id:
                return None
            if expected_endpoint_url is not _UNSET and current.endpoint_url != expected_endpoint_url:
                return None
            if expected_workload_generation is not None and current.workload_generation != expected_workload_generation:
                return None
            if expected_states is not None and current.state not in expected_states:
                return None
            deployment = await tx.get_inference_deployment(current.deployment_id)
            updates: dict[str, tp.Any] = {}
            if state is not _UNSET and isinstance(state, InferenceReplicaState):
                updates["state"] = state
            if (
                workload_generation is not _UNSET
                and isinstance(workload_generation, int)
                and not isinstance(workload_generation, bool)
            ):
                updates["workload_generation"] = workload_generation
            if cell_id is not _UNSET:
                updates["cell_id"] = cell_id
            if zone is not _UNSET:
                updates["zone"] = zone
            if endpoint_url is not _UNSET:
                updates["endpoint_url"] = endpoint_url
                if metrics_url is _UNSET:
                    if deployment is not None and isinstance(endpoint_url, str):
                        temp = current.model_copy(update={"endpoint_url": endpoint_url, "metrics_url": None})
                        updates["metrics_url"] = replica_endpoint_for_metrics(temp, deployment.engine_spec)
                    elif endpoint_url is None:
                        updates["metrics_url"] = None
            if metrics_url is not _UNSET:
                updates["metrics_url"] = metrics_url
            if telemetry is not _UNSET and isinstance(telemetry, InferenceReplicaTelemetry):
                updates["telemetry"] = telemetry
            if interruption_notice is not _UNSET:
                updates["interruption_notice"] = interruption_notice
            if soft_overlap_until is not _UNSET:
                updates["soft_overlap_until"] = soft_overlap_until
            if drain_started_at is not _UNSET:
                updates["drain_started_at"] = drain_started_at
            if drain_deadline_at is not _UNSET:
                updates["drain_deadline_at"] = drain_deadline_at
            if replaced_by_replica_id is not _UNSET:
                updates["replaced_by_replica_id"] = replaced_by_replica_id
            if replacing_replica_id is not _UNSET:
                updates["replacing_replica_id"] = replacing_replica_id
            if is_surge is not _UNSET and isinstance(is_surge, bool):
                updates["is_surge"] = is_surge
            if ready_at is not _UNSET:
                updates["ready_at"] = ready_at

            now = max(utcnow(), current.updated_at + timedelta(microseconds=1))
            if updates:
                updates["updated_at"] = now
                updated = current.model_copy(update=updates)
                await tx.put_inference_replica(updated)
            else:
                updated = current

            if cancel_workload:
                workload = await tx.get_workload(replica_id)
                if (
                    workload is not None
                    and workload.state not in TERMINAL_WORKLOAD_STATES
                    and workload.state is not WorkloadState.CANCELLING
                ):
                    await self._cancel_one(  # type: ignore[attr-defined]
                        tx,
                        _INFERENCE_CONTROLLER_PRINCIPAL,
                        workload,
                        "inference_replica.retired",
                    )
            return updated

    async def commit_inference_decision(
        self,
        deployment_id: str,
        *,
        kind: InferenceDecisionKind,
        from_replicas: int,
        to_replicas: int,
        reason: str,
        replica_id: str | None = None,
        replacement_replica_id: str | None = None,
        metrics_snapshot: dict[str, tp.Any] | None = None,
        desired_replicas: int | None = None,
        deployment_state: InferenceDeploymentState | None = None,
    ) -> InferenceDecisionRecord | None:
        async with self.repository.transaction() as tx:  # type: ignore[attr-defined]
            deployment = await tx.get_inference_deployment(deployment_id)
            if deployment is None or deployment.state is InferenceDeploymentState.DELETED:
                return None
            now = max(utcnow(), deployment.updated_at + timedelta(microseconds=1))
            updates: dict[str, tp.Any] = {}
            if desired_replicas is not None and desired_replicas != deployment.desired_replicas:
                updates["desired_replicas"] = desired_replicas
            if deployment_state is not None and deployment_state is not deployment.state:
                updates["state"] = deployment_state
            if updates:
                updates["updated_at"] = now
                updated = deployment.model_copy(update=updates)
                await tx.put_inference_deployment(updated)
            return await self._append_decision_in_tx(
                tx,
                deployment_id=deployment_id,
                kind=kind,
                from_replicas=from_replicas,
                to_replicas=to_replicas,
                reason=reason,
                replica_id=replica_id,
                replacement_replica_id=replacement_replica_id,
                metrics_snapshot=metrics_snapshot,
                now=now,
            )

    @staticmethod
    async def _append_decision_in_tx(
        tx: RepositorySession,
        *,
        deployment_id: str,
        kind: InferenceDecisionKind,
        from_replicas: int,
        to_replicas: int,
        reason: str,
        replica_id: str | None = None,
        replacement_replica_id: str | None = None,
        metrics_snapshot: dict[str, tp.Any] | None = None,
        now: datetime | None = None,
    ) -> InferenceDecisionRecord:
        latest = await tx.list_inference_decisions(deployment_id, limit=1)
        next_seq = 1 if not latest else latest[0].sequence + 1
        decision = InferenceDecisionRecord(
            deployment_id=deployment_id,
            sequence=next_seq,
            kind=kind,
            from_replicas=from_replicas,
            to_replicas=to_replicas,
            replica_id=replica_id,
            replacement_replica_id=replacement_replica_id,
            reason=reason[:512],
            metrics_snapshot=dict(metrics_snapshot or {}),
            decided_at=now or utcnow(),
        )
        await tx.put_inference_decision(decision)
        if next_seq > _MAX_INFERENCE_DECISIONS:
            await tx.delete_inference_decisions_before(deployment_id, sequence=next_seq - _MAX_INFERENCE_DECISIONS + 1)
        return decision
