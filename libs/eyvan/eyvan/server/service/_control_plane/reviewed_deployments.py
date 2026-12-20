# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Dashboard approvals and transactional execution of reviewed deployment operations."""

from __future__ import annotations

import typing as tp
from datetime import timedelta

from eyvan import records as rec
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service import _inference_helpers as _ih
from eyvan.server.service import deployment_review as review
from eyvan.server.service._control_plane import shared as _sh
from eyvan.server.service._inference_mutations import _inf_audit, _inf_bump_ts, _inf_save_and_audit, _pause_target
from eyvan.server.service._training_output import deployment_evidence

_DS = rec.InferenceDeploymentState
_RS = rec.InferenceReplicaState


class ReviewedDeploymentsMixin:
    """Preview, approve and execute deployment creation and lifecycle changes."""

    async def _require_reviewed_serving_placement(
        self, tx: RepositorySession, workload: rec.WorkloadRecord | None, cells: tp.Sequence[rec.CellRecord]
    ) -> bool:
        """Check actual acquisition or lease prices; return true for reviewed replicas."""
        if workload is None:
            return False
        metadata = workload.spec.metadata
        parent = workload.parent_workload_id
        # Placement already holds workload/cell locks. Use non-locking lookups:
        # inference mutations lock deployment -> replica -> workload, never the reverse.
        dep = await tx.get_inference_deployment_by_coordinator_workload(parent) if parent else None
        if dep is None:
            if metadata.get(_ih.INFERENCE_ROLE_META) == "replica":
                raise _sh.ConflictError("Serving replica has no current deployment")
            return False
        if dep.reviewed_hourly_limit is None:
            return False
        replicas = await tx.list_inference_replicas(dep.id, states=frozenset({_RS.PROVISIONING}))
        replica = next((r for r in replicas if r.replica_id == workload.id), None)
        if (
            dep.state is not _DS.ACTIVE
            or dep.desired_replicas == 0
            or (workload.org_id, workload.project_id) != (dep.org_id, dep.project_id)
            or workload.state is not rec.WorkloadState.PENDING
            or not workload.schedulable
            or workload.preemption_id is not None
            or metadata.get(_ih.INFERENCE_ROLE_META) != "replica"
            or metadata.get(_ih.INFERENCE_DEPLOYMENT_ID_META) != dep.id
            or metadata.get(_ih.INFERENCE_REVISION_META) != str(dep.revision)
            or replica is None
            or replica.is_surge
            or replica.deployment_revision != dep.revision
            or replica.workload_generation != workload.generation
        ):
            raise _sh.ConflictError("Stale reviewed serving replica or workload generation")
        # One physical cell per replica, including for multi-pod serving. Prices
        # are not part of the template fingerprint and can drift after spawn.
        if len(cells) != 1:
            raise _sh.ConflictError("Reviewed serving requires exactly one cell per replica")
        cell = cells[0]
        labels = workload.spec.required_labels
        if (
            cell.worker_count != dep.capacity_policy.pods
            or cell.accelerator_type != dep.capacity_policy.shape
            or not cell.pool_id
            or cell.pool_id != labels.get(rec.POOL_LABEL)
            or not labels.get(rec.POOL_TEMPLATE_LABEL)
            or cell.labels.get(rec.POOL_TEMPLATE_LABEL) != labels[rec.POOL_TEMPLATE_LABEL]
        ):
            raise _sh.ConflictError("Serving placement no longer matches the reviewed capacity")
        review.cell_hourly_quote(cell, dep.autoscale_policy.max_replicas, dep.reviewed_hourly_limit)
        return True

    async def _deployment_operation_target(
        self, tx: RepositorySession, principal: rec.Principal, org_id: str, project_id: str, operation: str, key: str
    ) -> dict[str, object] | None:
        scope = review.receipt_scope(org_id, project_id, principal.subject)
        creating = operation == "create_deployment"
        record = await tx.get_idempotency(scope, review.EXECUTE if creating else review.CHANGE, key)
        if record is None or record.resource_type != "inference_deployment":
            return None
        if creating:
            if record.deployment_creation is None or record.deployment_creation.id != record.resource_id:
                return None
        elif record.deployment_change is None:
            return None
        try:
            dep = await self._inf_load_deployment(tx, principal, record.resource_id)
        except (_sh.NotFoundError, _sh.AuthorizationError):
            return None
        if (dep.org_id, dep.project_id) != (org_id, project_id):
            return None
        return {"deployment_id": dep.id, "state": dep.state.value}

    async def _review_actor(
        self,
        tx: RepositorySession,
        principal: rec.Principal,
        credential_grants: tp.Sequence[rec.RoleGrant],
        request: review.DeploymentReview | review.DeploymentChange,
        dep: rec.InferenceDeploymentRecord | None = None,
        *,
        acquire_locks: bool = False,
    ) -> rec.Principal:
        org, project = request.org_id, request.project_id
        creating = isinstance(request, review.DeploymentReview)
        if acquire_locks:
            # Follow admission order before live_principal locks the user. Row locks
            # serialize edits, but cannot stop a grant expiring during later waits.
            self._auth(principal, rec.Permission.OPERATE, org, project)
            await self._lock_admission_scope(tx, org, project)
            await self._require_registered_scope(tx, org, project)
            await tx.get_policy(org, project)
            if creating and self.governance_enabled:
                await self._lock_resource_caps(tx, principal.subject)
        actor = await review.live_principal(tx, principal, credential_grants)
        self._auth(actor, rec.Permission.OPERATE, org, project)
        if creating or (dep is not None and request.requires_submit(dep)):
            self._auth(actor, rec.Permission.SUBMIT, org, project)
        return actor

    async def _review_inputs(
        self, tx: RepositorySession, principal: rec.Principal, intent: review.DeploymentReview
    ) -> tuple[rec.InferenceEngineSpec, float, str]:
        org, project = intent.org_id, intent.project_id
        for perm in (rec.Permission.SUBMIT, rec.Permission.OPERATE):
            self._auth(principal, perm, org, project)
        await self._require_registered_scope(tx, org, project)
        self._inference_sealer()
        if await tx.get_inference_deployment_by_slug(org, project, intent.slug) is not None:
            raise _sh.ConflictError("Deployment slug unavailable")
        pin = intent.engine_spec
        workflow = await self._wf_load_visible(tx, principal, pin.workflow_id, org_id=org, project_id=project)
        if workflow.archived or workflow.latest_version != pin.workflow_version or workflow.actions != ("serve",):
            raise _sh.ConflictError("Review requires the current, unarchived serving revision")
        cap, auto = intent.capacity(), intent.autoscale()
        engine = await self._hydrate_and_validate_engine_spec(
            tx, principal, org, project, rec.InferenceEngineSpec.model_validate(pin.model_dump()), cap
        )
        runtime = engine.easydel_runtime
        if runtime is not None and runtime.install_mode == "easydel_setup" and runtime.resolved_commit is None:
            raise _sh.ConflictError("Review requires a resolved EasyDeL commit or a preinstalled runtime")
        evidence = {}
        if (evaluation := intent.evaluation) is not None:
            if not self.training_handoff_enabled:
                raise _sh.UnavailableError("Verified training output handoff is not enabled on this plane")
            evidence["evaluation"] = await deployment_evidence(
                tx, self.authorizer, principal, org, project, evaluation.workload_id, evaluation.generation, engine
            )
        pools = _ih.serving_pools(await tx.list_capacity_pools(), org, cap)
        quote = review.hourly_quote(pools, cap.pods, auto.max_replicas, intent.max_hourly_cost)
        policy = await tx.get_policy(org, project)
        fingerprint = _sh._fingerprint(
            {
                "intent": intent.model_dump(mode="json", exclude_none=True),
                **evidence,
                "engine": _sh._fingerprint(engine),
                "policy": _sh._fingerprint(policy) if policy else None,
                "candidates": review.pool_fingerprint(pools),
            }
        )
        return engine, quote, fingerprint

    async def preview_reviewed_deployment(
        self, principal: rec.Principal, intent: review.DeploymentReview
    ) -> dict[str, object]:
        async with self._read_session() as tx:
            engine, quote, _ = await self._review_inputs(tx, principal, intent)
        return {
            "submitted": False,
            "placement_guaranteed": False,
            "requires_dashboard_approval": True,
            **intent.evaluation_receipt(),
            "workflow_version": engine.workflow_version,
            "engine": engine.engine.value,
            "capacity_class": "spot",
            "pods_per_replica": intent.capacity_policy.pods,
            "desired_replicas": intent.autoscale_policy.target_replicas,
            "max_pods": intent.max_pods,
            "projected_max_hourly_cost": quote,
            "max_hourly_cost": intent.max_hourly_cost,
            "deployment_endpoint_path": f"/inference/{intent.slug}/v1",
            "next_action": "Review the pinned revision and hourly limit in the dashboard. Retrieve keys there only.",
            "unchecked": ["total_lifetime_cost", "quota", "placement", "hardware_readiness"],
        }

    async def approve_inference_deployment(
        self, principal: rec.Principal, intent: review.DeploymentReview, *, credential_grants: tp.Sequence[rec.RoleGrant]
    ) -> dict[str, object]:
        async with self.repository.transaction() as tx:
            actor = await self._review_actor(tx, principal, credential_grants, intent, acquire_locks=True)
            _, _, fingerprint = await self._review_inputs(tx, actor, intent)
            await self._review_actor(tx, principal, credential_grants, intent)
            result = await review.issue(tx, actor.subject, intent, fingerprint)
            await self._review_actor(tx, principal, credential_grants, intent)
            return result

    async def create_reviewed_deployment(
        self,
        principal: rec.Principal,
        intent: review.DeploymentReview,
        *,
        approval_id: str,
        idempotency_key: str,
        credential_grants: tp.Sequence[rec.RoleGrant],
    ) -> tuple[rec.DeploymentCreationReceipt, bool]:
        org, project = intent.org_id, intent.project_id
        scope = intent.scope(principal.subject)
        # Preserve the original approval and replay fingerprint for unpinned deployments.
        spec = intent.model_dump(mode="json", exclude_none=True)
        key, fp = self._idemp_key_fp(idempotency_key, {"approval_id": approval_id, "intent": _sh._fingerprint(spec)})
        async with self.repository.transaction() as tx:
            actor = await self._review_actor(tx, principal, credential_grants, intent, acquire_locks=True)
            # The actor-scoped receipt survives retirement and never contains a key or engine config.
            if record := await self._idempotent_resource(tx, scope, review.EXECUTE, key, fp):
                await self._review_actor(tx, principal, credential_grants, intent)
                replay = record.deployment_creation
                if replay is None or replay.id != record.resource_id or replay.slug != intent.slug:
                    raise _sh.ConflictError("Missing deployment creation receipt")
                return replay, True
            permit = await review.require_unused(tx, scope, approval_id)
            engine, _, fingerprint = await self._review_inputs(tx, actor, intent)
            actor = await self._review_actor(tx, principal, credential_grants, intent)
            review.verify(permit, fingerprint)
            dep, _ = await self._persist_inference_deployment(
                tx,
                actor,
                org_id=org,
                project_id=project,
                clean_slug=intent.slug,
                clean_name=intent.name,
                hydrated=engine,
                capacity_policy=intent.capacity(),
                auto=intent.autoscale(),
                drain=rec.InferenceDrainPolicy(max_surge_replicas=0),
                router=rec.InferenceRouterPolicy(),
                scope=scope,
                idem_key=_sh._fingerprint({"key": key}),
                reviewed_hourly_limit=intent.max_hourly_cost,
            )
            receipt = rec.DeploymentCreationReceipt(id=dep.id, slug=dep.slug, state=dep.state, revision=dep.revision)
            await tx.put_idempotency(
                rec.IdempotencyRecord(
                    scope=scope,
                    operation=review.EXECUTE,
                    key=key,
                    fingerprint=fp,
                    resource_type="inference_deployment",
                    resource_id=dep.id,
                    deployment_creation=receipt,
                )
            )
            await self._record_idempotency(tx, scope, review.CONSUME, approval_id, fp, "inference_deployment", dep.id)
            await _inf_audit(
                tx,
                actor.subject,
                dep,
                "inference_deployment.approval_consumed",
                payload={"approval_id": approval_id, **intent.evaluation_receipt()},
            )
            await self._review_actor(tx, principal, credential_grants, intent)
            review.verify(permit, fingerprint)
            return receipt, False

    async def _change_inputs(
        self, tx: RepositorySession, actor: rec.Principal, change: review.DeploymentChange
    ) -> tuple[rec.InferenceDeploymentRecord, rec.InferenceReplicaRecord | None, str]:
        dep = await self._inf_load_deployment(
            tx, actor, change.deployment_id, manage=True, allow_reviewed=True, reject_deleting=True
        )
        if (dep.org_id, dep.project_id) != (change.org_id, change.project_id):
            raise _sh.NotFoundError("Deployment unavailable")
        review.validate_change(dep, change)
        evidence = {
            "change": _sh._fingerprint(change),
            "deployment": _sh._fingerprint(dep.model_copy(update={"last_request_at": None})),
        }
        replica = None
        if change.action == "retire":
            if any(r.state is not _RS.TERMINATED for r in await tx.list_inference_replicas(dep.id)) or any(
                w.state not in _sh.TERMINAL_WORKLOAD_STATES
                for w in await tx.list_child_workloads(dep.coordinator_workload_id)
            ):
                raise _sh.ConflictError("Wait for the paused deployment and its workloads to drain")
        if change.replica_id is not None:
            replica = await tx.get_inference_replica(change.replica_id)
            if replica is None or replica.deployment_id != dep.id:
                raise _sh.NotFoundError("Replica unavailable")
            child = await tx.get_workload(replica.replica_id)
            if (
                replica.state is not _RS.READY
                or replica.interruption_notice is not None
                or replica.deployment_revision != dep.revision
                or child is None
                or child.generation != replica.workload_generation
                or child.state in _sh.TERMINAL_WORKLOAD_STATES
            ):
                raise _sh.ConflictError("Replica no longer eligible for operator drain")
            evidence["replica"] = _sh._fingerprint(replica.model_dump(mode="json", exclude={"updated_at", "telemetry"}))
        # A missing supply quote must never block stopping or retiring a deployment.
        if change.requires_submit(dep):
            self._auth(actor, rec.Permission.SUBMIT, dep.org_id, dep.project_id)
            pools = _ih.select_candidate_pools(await tx.list_capacity_pools(), dep)
            assert dep.reviewed_hourly_limit is not None
            review.hourly_quote(
                pools, dep.capacity_policy.pods, dep.autoscale_policy.max_replicas, dep.reviewed_hourly_limit
            )
            evidence["pools"] = review.pool_fingerprint(pools)
            policy = await tx.get_policy(dep.org_id, dep.project_id)
            evidence["policy"] = _sh._fingerprint(policy) if policy else ""
        return dep, replica, _sh._fingerprint(evidence)

    async def approve_deployment_change(
        self, principal: rec.Principal, change: review.DeploymentChange, *, credential_grants: tp.Sequence[rec.RoleGrant]
    ) -> dict[str, object]:
        async with self.repository.transaction() as tx:
            actor = await self._review_actor(tx, principal, credential_grants, change, acquire_locks=True)
            dep, _, fingerprint = await self._change_inputs(tx, actor, change)
            await self._review_actor(tx, principal, credential_grants, change, dep)
            result = await review.issue(tx, actor.subject, change, fingerprint)
            await self._review_actor(tx, principal, credential_grants, change, dep)
            return result

    async def apply_deployment_change(
        self,
        principal: rec.Principal,
        change: review.DeploymentChange,
        *,
        approval_id: str,
        idempotency_key: str,
        credential_grants: tp.Sequence[rec.RoleGrant],
    ) -> tuple[rec.DeploymentChangeReceipt, bool]:
        scope = change.scope(principal.subject)
        key, fp = self._idemp_key_fp(idempotency_key, {"approval_id": approval_id, "change": _sh._fingerprint(change)})
        async with self.repository.transaction() as tx:
            actor = await self._review_actor(tx, principal, credential_grants, change, acquire_locks=True)
            if record := await self._idempotent_resource(tx, scope, review.CHANGE, key, fp):
                await self._review_actor(tx, principal, credential_grants, change)
                if record.deployment_change is None or record.resource_id != change.deployment_id:
                    raise _sh.ConflictError("Missing deployment decision receipt")
                return record.deployment_change, True
            permit = await review.require_unused(tx, scope, approval_id)
            dep, replica, fingerprint = await self._change_inputs(tx, actor, change)
            actor = await self._review_actor(tx, principal, credential_grants, change, dep)
            review.verify(permit, fingerprint)
            updates = {}
            if change.action == "retire":
                await self._inf_cancel_live_workload(
                    tx,
                    actor,
                    await tx.get_workload(dep.coordinator_workload_id),
                    "inference_deployment.coordinator_cancelled",
                )
                await tx.delete_inference_deployment(dep.id)
                await _inf_audit(
                    tx,
                    actor.subject,
                    dep,
                    "inference_deployment.deleted",
                    previous_state=dep.state.value,
                    new_state=_DS.DELETED.value,
                    payload={"approval_id": approval_id},
                )
                state, count = _DS.DELETED, 0
            else:
                if change.desired_replicas is not None:
                    updated = await self._scale_in_tx(tx, actor, dep, change.desired_replicas, None, None)
                else:
                    if replica is not None:
                        now = _sh.utcnow()
                        await tx.put_inference_replica(
                            replica.model_copy(
                                update={
                                    "state": _RS.DRAINING,
                                    "drain_started_at": now,
                                    "drain_deadline_at": now + timedelta(seconds=dep.drain_policy.drain_timeout_s),
                                    "updated_at": _inf_bump_ts(replica.updated_at, now),
                                }
                            )
                        )
                        await self._append_decision_in_tx(
                            tx,
                            dep.id,
                            rec.InferenceDecisionKind.DRAIN_START,
                            dep.desired_replicas,
                            dep.desired_replicas,
                            "operator drain",
                            replica_id=replica.replica_id,
                        )
                    else:
                        updates["state"] = _pause_target(dep, change.action == "pause")
                    updated, _ = await _inf_save_and_audit(
                        tx,
                        dep,
                        updates,
                        actor.subject,
                        f"inference_deployment.{change.action}",
                        payload={"replica_id": change.replica_id},
                    )
                state, count = updated.state, updated.desired_replicas
                await _inf_audit(
                    tx,
                    actor.subject,
                    updated,
                    "inference_deployment.approval_consumed",
                    payload={"approval_id": approval_id, "action": change.action},
                )
            receipt = rec.DeploymentChangeReceipt(
                state=state, previous_replicas=dep.desired_replicas, desired_replicas=count
            )
            await tx.put_idempotency(
                rec.IdempotencyRecord(
                    scope=scope,
                    operation=review.CHANGE,
                    key=key,
                    fingerprint=fp,
                    resource_type="inference_deployment",
                    resource_id=dep.id,
                    deployment_change=receipt,
                )
            )
            await self._record_idempotency(tx, scope, review.CONSUME, approval_id, fp, "inference_deployment", dep.id)
            await self._review_actor(tx, principal, credential_grants, change, dep)
            review.verify(permit, fingerprint)
        if change.action == "retire":
            self._telemetry_history_store().pop(change.deployment_id, None)
        return receipt, False
