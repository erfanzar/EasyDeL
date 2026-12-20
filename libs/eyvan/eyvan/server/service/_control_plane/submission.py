# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.capacity.intent import CapacityDecision, CapacityIntent
from eyvan.server.service import capacity_resolution as resolution
from eyvan.server.service import deployment_review
from eyvan.server.service._control_plane import shared as s
from eyvan.server.service._training_output import TrainingHandoff


class SubmissionMixin:
    """Transactional workload and pool-workload submission operations."""

    async def resolve_capacity(
        self, principal: s.Principal, *, org_id: str, project_id: str, capacity: CapacityIntent
    ) -> CapacityDecision:
        """Review a scoped TPU target without creating supply, reservations or receipts."""
        return (await self._review_capacity(principal, org_id, project_id, capacity)).decision

    async def resolve_capacity_spec(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        capacity: CapacityIntent,
        spec: s.WorkloadDefinition,
    ) -> tuple[CapacityDecision, s.WorkloadDefinition]:
        """Preview the command's admission resources, including a not-yet-declared pool.

        Blocked decisions leave the spec unchanged. The returned placement is for
        preflight only; submit the original request with the reviewed fingerprint.
        """
        review = await self._review_capacity(principal, org_id, project_id, capacity)
        if review.pool is not None:
            spec = resolution.pin_command(spec, review.pool, capacity)
        return review.decision, spec

    async def _review_capacity(
        self, principal: s.Principal, org_id: str, project_id: str, capacity: CapacityIntent
    ) -> resolution.Resolution:
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        async with self._read_session() as tx:
            view = await self._capacity_view(tx, principal, org_id, project_id, capacity)
        review = await view.resolve(self.automatic_capacity)
        if review.decision.decision == "would_create" and review.pool is not None:
            # Discovery runs outside the snapshot; do not return a newly proposed
            # target to a credential that lost its authority during the lookup.
            async with self._read_session() as tx:
                await self._authorize_capacity_actor(tx, principal, org_id, project_id)
                if not await self._automatic_access(tx, principal.subject, org_id, project_id, [review.pool]):
                    return view.blocked("automatic_capacity_disabled")
        return review

    async def _authorize_capacity_actor(
        self, tx: s.RepositorySession, principal: s.Principal, org_id: str, project_id: str
    ) -> s.rec.UserRecord | None:
        # Team tokens carry no intrinsic grants. Re-read the durable grants and
        # credential after waits rather than trusting the initial HTTP snapshot.
        if principal._team_token_id is not None:
            principal = await deployment_review.live_principal(tx, principal, ())
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        user = await tx.get_user(principal.subject)
        if user is not None and user.disabled:
            raise s.AuthorizationError("Account disabled")
        return user

    async def _capacity_view(
        self,
        tx: s.RepositorySession,
        principal: s.Principal,
        org_id: str,
        project_id: str,
        capacity: CapacityIntent,
        *,
        lock_target: s.rec.CapacityPoolRecord | None = None,
    ) -> resolution.CapacityView:
        await self._require_registered_scope(tx, org_id, project_id)
        policy = await tx.get_policy(org_id, project_id)
        if lock_target is not None and self.governance_enabled:
            await self._lock_resource_caps(tx, principal.subject)
        user = await self._authorize_capacity_actor(tx, principal, org_id, project_id)
        if lock_target is not None:
            scope = s._scope(org_id, project_id)
            await tx.get_idempotency(scope, "budget.settle", scope)
        budget = await tx.get_budget(org_id, project_id)
        reservations = []
        if budget is not None and budget.hard_limit:
            budget = self._rolled_budget(budget, s.utcnow())
            reservations = [
                lease
                for lease in await tx.list_leases(org_id=org_id, project_id=project_id)
                if lease.state in s.ACTIVE_LEASE_STATES
            ]
        if lock_target is not None:
            # Serialize missing fleets and pool IDs with manual declarations.
            await self._lock_capacity_declaration(tx, lock_target.fleet_name, (lock_target.id,))
            ids = {lock_target.id}
            if lock_target.quota_group:
                ids.update(p.id for p in await tx.list_capacity_pools() if p.quota_group == lock_target.quota_group)
            for pool_id in sorted(ids):
                await tx.get_capacity_pool(pool_id)
        pools = await tx.list_capacity_pools()
        # A request-scoped grant is sufficient for operator pools. Automatic
        # supply also needs durable authority that the controller can recover.
        automatic_submit = False
        if (
            user is not None
            and self.automatic_capacity is not None
            and capacity.capacity_class is s.rec.CapacityClass.SPOT
        ):
            submitter = await self._automatic_submitter(tx, principal.subject, org_id, project_id)
            automatic_submit = submitter is not None
        return resolution.CapacityView(
            org_id,
            project_id,
            principal.subject,
            capacity,
            policy,
            user.allowed_fleets if user else None,
            pools,
            budget,
            reservations,
            automatic_submit=automatic_submit,
        )

    async def _submit_with_capacity(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        capacity: CapacityIntent,
        capacity_fingerprint: str | None,
        operation: str,
        key: str,
        fingerprint: str,
        build: s.tp.Callable[[s.rec.CapacityPoolRecord], s.WorkloadDefinition],
        parent_workload_id: str | None = None,
    ) -> tuple[s.WorkloadRecord, bool]:
        scope = s._scope(org_id, project_id)
        fp = s._fingerprint(
            {"request": fingerprint, "actor": principal.subject, "capacity": capacity.model_dump(mode="json")}
        )

        async def replay(tx: s.RepositorySession) -> s.WorkloadRecord | None:
            workload = await self._replayed_workload(tx, scope, operation, key, fp)
            if workload and (workload.org_id, workload.project_id, workload.created_by) != (
                org_id,
                project_id,
                principal.subject,
            ):
                raise s.ConflictError("Idempotency-Key was already used with a different request")
            if workload:
                await self._authorize_capacity_actor(tx, principal, org_id, project_id)
            return workload

        async with self._read_session() as tx:
            if previous := await replay(tx):
                return previous, True
            view = await self._capacity_view(tx, principal, org_id, project_id, capacity)
        # Never hold a transaction across remote discovery. The second replay check
        # covers a concurrent commit even when the provider returned a rejection.
        preview = await view.resolve(self.automatic_capacity)
        async with self.repository.transaction() as tx:
            if previous := await replay(tx):
                return previous, True
            target = preview.reviewed_pool(capacity_fingerprint)
            if parent_workload_id is not None:
                parent = await self._require_live_parent(tx, parent_workload_id, org_id, project_id)
                await s.require_unreviewed_workload(tx, parent)
            await self._lock_admission_scope(tx, org_id, project_id)
            current = await self._capacity_view(tx, principal, org_id, project_id, capacity, lock_target=target)
            proposal = target if preview.decision.decision == "would_create" else None
            selected = current.select(self.automatic_capacity, proposal)
            if selected is None:
                raise s.ConflictError("Capacity changed; review again before submitting")
            pool = selected.reviewed_pool(capacity_fingerprint)
            spec = build(pool)
            if selected.decision.decision == "would_create":
                if current.overlaps(pool) != view.overlaps(pool):
                    raise s.ConflictError("Capacity changed during discovery; review again before submitting")
                preview.require_fresh_quota()
                await tx.put_capacity_pool(pool)
                await self._audit_scoped(
                    tx,
                    principal,
                    "capacity_pool",
                    pool.id,
                    "capacity_pool.created",
                    {"fleet_name": pool.fleet_name, "generation": pool.generation},
                    scope=(org_id, project_id),
                )
            stored = await self._store_workload(
                tx,
                principal,
                org_id=org_id,
                project_id=project_id,
                spec=spec,
                operation=operation,
                key=key,
                fingerprint=fp,
                parent_workload_id=parent_workload_id,
                resolved_pool_id=pool.id,
            )
            await self._authorize_capacity_actor(tx, principal, org_id, project_id)
            if pool.automatic_policy_id and not await self._automatic_access(
                tx, principal.subject, org_id, project_id, [pool]
            ):
                raise s.ConflictError("Automatic capacity access withdrawn during admission")
            if selected.decision.decision == "would_create":
                preview.require_fresh_quota()
            return stored

    async def submit_workload(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        spec: s.WorkloadDefinition,
        idempotency_key: str,
        parent_workload_id: str | None = None,
        capacity: CapacityIntent | None = None,
        capacity_fingerprint: str | None = None,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Create a workload or replay the resource bound to the same request key."""
        spec, key, fp = await self._prepare_workload_submission(
            principal, org_id, project_id, spec, idempotency_key, parent_workload_id
        )
        resolution.require_review(capacity, capacity_fingerprint)
        if capacity is not None:
            return await self._submit_with_capacity(
                principal,
                org_id=org_id,
                project_id=project_id,
                capacity=capacity,
                capacity_fingerprint=capacity_fingerprint,
                operation="workload.submit",
                key=key,
                fingerprint=fp,
                build=lambda pool: resolution.pin_command(spec, pool, capacity),
                parent_workload_id=parent_workload_id,
            )
        async with self.repository.transaction() as tx:
            if parent_workload_id is not None:
                parent = s.require_record(
                    await tx.get_workload(parent_workload_id), "parent workload", parent_workload_id
                )
                s.subjobs_svc.validate_parent((org_id, project_id), parent)
                await s.require_unreviewed_workload(tx, parent)
            return await self._store_workload(
                tx,
                principal,
                org_id=org_id,
                project_id=project_id,
                spec=spec,
                operation="workload.submit",
                key=key,
                fingerprint=fp,
                parent_workload_id=parent_workload_id,
            )

    async def _prepare_workload_submission(
        self,
        principal: s.Principal,
        org_id: str,
        project_id: str,
        spec: s.WorkloadDefinition,
        idempotency_key: str,
        parent_workload_id: str | None = None,
    ) -> tuple[s.WorkloadDefinition, str, str]:
        """Resolve non-transactional inputs before opening the caller's admission transaction."""
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        await self._authorize_callable_spec(spec, org_id=org_id, project_id=project_id)
        key, fp = self._workload_submission_key(org_id, project_id, spec, idempotency_key, parent_workload_id)
        return await self.resolve_locality_preferences(spec), key, fp

    def _workload_submission_key(self, org_id, project_id, spec, idempotency_key, parent_workload_id=None):
        # Fingerprint before locality enrichment so fleet history never turns replays into conflicts.
        return self._idemp_key_fp(
            idempotency_key,
            {
                "org_id": org_id,
                "project_id": project_id,
                "spec": spec.model_dump(mode="json"),
                "parent_workload_id": parent_workload_id,
            },
        )

    async def submit_pool_workload(
        self,
        principal: s.Principal,
        *,
        fleet_name: str,
        node_type: str,
        org_id: str,
        project_id: str,
        command: str,
        pods: int = 1,
        zone: str | None = None,
        idempotency_key: str,
        expected_workflow: tuple[str, int] | None = None,
        handoff: TrainingHandoff | None = None,
        tx: s.RepositorySession | None = None,
        capacity: CapacityIntent | None = None,
        capacity_fingerprint: str | None = None,
        **options: s.tp.Any,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Queue one command on a logical fleet node type, deriving placement intent."""
        opts = self._parse_pool_opts(options, allow_workspace=True)
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        ws = opts["workspace"]
        scope = s._scope(org_id, project_id)
        op = "workload.submit_pool"
        fp_data = {
            "fleet_name": fleet_name,
            "node_type": node_type,
            "org_id": org_id,
            "project_id": project_id,
            "command": command,
            "pods": pods,
            "zone": zone,
            "workspace": ws.model_dump(mode="json") if ws is not None else None,
            **self._pool_submit_fingerprint_fields(opts),
        }
        key, fp = self._idemp_key_fp(idempotency_key, fp_data)
        resolution.require_review(capacity, capacity_fingerprint)
        if capacity is not None:
            if tx is not None or handoff is not None or expected_workflow is not None:
                raise s.InputError("Reviewed placement requires a standalone submission")
            if node_type != capacity.accelerator_type or zone not in (None, capacity.zone):
                raise s.InputError("Pool path or zone conflicts with capacity intent")
            return await self._submit_with_capacity(
                principal,
                org_id=org_id,
                project_id=project_id,
                capacity=capacity,
                capacity_fingerprint=capacity_fingerprint,
                operation=op,
                key=key,
                fingerprint=fp,
                build=lambda pool: self._reviewed_pool_spec(
                    pool,
                    capacity,
                    fleet_name,
                    pods,
                    opts,
                    s.rec.CommandExecution(command=command),
                    s.PlacementMode.ATOMIC,
                ),
            )
        async with self._tx_scope(tx) as tx:
            if handoff is not None:
                # Separate the stable, subject-bound operation from untrusted pool submission keys.
                op, fp = s.rec.TRAINING_EVALUATION_OPERATION, handoff.fingerprint
                await self._lock_settlement(tx, handoff.approval.workload_id)
                await self._lock_admission_scope(tx, org_id, project_id)
                await handoff.recheck(tx, self.authorizer, principal, org_id, project_id)
                await self._wf_check_idem(tx, scope, "evaluation.kickoff", handoff.transport_key, fp)
            if (replayed := await self._replayed_workload(tx, scope, op, key, fp)) is not None:
                if handoff is not None:
                    await self._wf_put_idem(
                        tx, scope, "evaluation.kickoff", handoff.transport_key, fp, "evaluation_kickoff", replayed.id
                    )
                return replayed, True
            if expected_workflow is not None:
                # Check in the same transaction that queues the workload, after ref resolution.
                workflow_id, version = expected_workflow
                current = await self._wf_load_visible(tx, principal, workflow_id, org_id=org_id, project_id=project_id)
                if current.archived or current.latest_version != version:
                    raise s.ConflictError("Workflow changed; preview again before submitting")
            spec = await self._pool_command_spec(
                tx,
                fleet_name=fleet_name,
                node_type=node_type,
                org_id=org_id,
                project_id=project_id,
                command=command,
                pods=pods,
                zone=zone,
                handoff=handoff,
                opts=opts,
            )
            workload, replayed = await self._store_workload(
                tx,
                principal,
                org_id=org_id,
                project_id=project_id,
                spec=spec,
                operation=op,
                key=key,
                fingerprint=fp,
                training_output=handoff.verified_output if handoff else None,
            )
            if handoff is not None:
                await self._wf_put_idem(
                    tx, scope, "evaluation.kickoff", handoff.transport_key, fp, "evaluation_kickoff", workload.id
                )
                await handoff.record_launch(tx, workload)
            return workload, replayed

    async def preview_pool_workload(
        self,
        principal: s.Principal,
        *,
        fleet_name: str,
        node_type: str,
        org_id: str,
        project_id: str,
        command: str,
        pods: int,
        zone: str | None,
        handoff: TrainingHandoff | None,
        **options: s.tp.Any,
    ) -> s.WorkloadDefinition:
        """Resolve placement without reserving resources or consuming a submission key."""
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        opts = self._parse_pool_opts(options, allow_workspace=True)
        async with self._read_session() as tx:
            if handoff is not None:
                await handoff.recheck(tx, self.authorizer, principal, org_id, project_id)
                if handoff.verified_output.expired(s.utcnow()):
                    raise s.ConflictError("Training evaluation approval expired")
            return await self._pool_command_spec(
                tx,
                fleet_name=fleet_name,
                node_type=node_type,
                org_id=org_id,
                project_id=project_id,
                command=command,
                pods=pods,
                zone=zone,
                handoff=handoff,
                opts=opts,
            )

    async def _pool_command_spec(
        self,
        tx: s.RepositorySession,
        *,
        fleet_name: str,
        node_type: str,
        org_id: str,
        project_id: str,
        command: str,
        pods: int,
        zone: str | None,
        handoff: TrainingHandoff | None,
        opts: s.tp.Mapping[str, object],
    ) -> s.WorkloadDefinition:
        """Resolve the same command placement for an authorized preview and for transactional submission."""
        if opts["tpu_chips"] is not None and pods != 1:
            raise s.InputError("a TPU chip request runs on one host; it cannot be combined with pods > 1")
        subject = f"fleet node type {fleet_name}/{node_type}"
        fleet_pools = await resolution.legacy_pools(tx, fleet_name=fleet_name)
        matching = [p for p in fleet_pools if p.node_type == node_type] or [
            p for p in fleet_pools if p.accelerator_type == node_type
        ]
        if not matching:
            raise s.NotFoundError(f"{subject} was not found")
        if zone is not None:
            if not (pinned := [p for p in matching if p.zone == zone]):
                avail = sorted({p.zone for p in matching if p.zone is not None})
                detail = f"; it has pools in {', '.join(avail)}" if avail else ""
                raise s.NotFoundError(f"{subject} has no pool in zone {zone}{detail}")
            matching = pinned
        if handoff is not None:
            budget = await tx.get_budget(org_id, project_id)
            duration = opts["estimated_duration_seconds"]
            if type(duration) is not int:
                raise s.InputError("Evaluation duration must be in seconds")
            matching = handoff.eligible_pools(
                matching,
                self._rolled_budget(budget, s.utcnow()) if budget else None,
                pods,
                duration,
            )
        pool, alt_ids, alt_templates = self._pick_interchangeable_pool(
            matching,
            ambiguity_error=(
                f"{subject} is ambiguous: its pools differ in admission width or topology, so they are not "
                "interchangeable. Name one pool directly, or make them match to use them as cross-zone alternates."
            ),
        )
        self._check_pool_limits(
            pool,
            pods,
            subject,
            "use the advanced workload submission API",
            subject,
            "the job",
            flex_opts=opts,
            check_multislice=True,
        )
        return self._pool_execution_spec(
            pool,
            (alt_ids, alt_templates),
            s.rec.CommandExecution(command=command),
            pods,
            opts,
            fleet_name=fleet_name,
            default_name=f"{fleet_name}/{node_type}",
            placement=s.PlacementMode.ATOMIC,
        )
