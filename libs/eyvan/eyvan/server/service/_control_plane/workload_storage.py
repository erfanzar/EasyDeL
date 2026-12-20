# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s
from eyvan.server.service._training_output import manifest_uri


class WorkloadStorageMixin:
    """Transactional workload storage operations."""

    async def _replayed_workload(
        self, tx, scope: str, operation: str, key: str, fingerprint: str
    ) -> s.WorkloadRecord | None:
        return await self._replay_or_none(tx, scope, operation, key, fingerprint, tx.get_workload, "workload")

    @staticmethod
    async def _require_live_parent(
        tx, parent_id: str, org_id: str, project_id: str, *, expected_generation=None, after_scope_check=None
    ):
        parent = s.require_record(await tx.get_workload(parent_id), "parent workload", parent_id)
        s.subjobs_svc.validate_parent((org_id, project_id), parent)
        if after_scope_check is not None:
            after_scope_check(parent)
        if parent.state in s.TERMINAL_WORKLOAD_STATES or parent.state is s.WorkloadState.CANCELLING:
            raise s.ConflictError(f"parent workload {parent_id!r} is {parent.state.value}; it cannot gain new children")
        if expected_generation is not None and parent.generation != expected_generation:
            raise s.ConflictError(
                f"parent workload {parent_id!r} is at generation {parent.generation}, not the "
                f"{expected_generation} the capability was issued for; resubmit against the current attempt"
            )
        return parent

    async def _store_workload(
        self,
        tx,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        spec: s.WorkloadDefinition,
        scope: str | None = None,
        operation: str,
        key: str,
        fingerprint: str,
        parent_workload_id: str | None = None,
        expected_parent_generation: int | None = None,
        training_output: s.rec.VerifiedTrainingOutput | None = None,
        schedulable: bool = True,
        coordination_kind: s.rec.CoordinationKind | None = None,
        depends_on: tuple[str, ...] = (),
        created_by: str | None = None,
        resolved_pool_id: str | None = None,
    ) -> tuple[s.WorkloadRecord, bool]:
        scope = scope or s._scope(org_id, project_id)
        if (replayed := await self._replayed_workload(tx, scope, operation, key, fingerprint)) is not None:
            if operation == "workload.submit" and (replayed.org_id, replayed.project_id, replayed.created_by) != (
                org_id,
                project_id,
                created_by or principal.subject,
            ):
                raise s.ConflictError("Idempotency-Key was already used with a different request")
            return replayed, True
        await self._require_registered_scope(tx, org_id, project_id)
        owner = created_by or principal.subject
        policy = await tx.get_policy(org_id, project_id)
        allowance = await self._local_allowance(tx, owner, org_id, project_id, spec)
        if policy is not None:
            self._validate_workload_policy(spec, allowance.policy(policy))
        self._validate_secret_mounts(spec, policy)
        if parent_workload_id is not None:
            await self._require_live_parent(
                tx, parent_workload_id, org_id, project_id, expected_generation=expected_parent_generation
            )
        if isinstance(spec.execution, s.rec.CallableExecution):
            await self._require_team_callable(tx, subject=owner, org_id=org_id, project_id=project_id, spec=spec)  # type: ignore[attr-defined]
        verdict = await self._governance_admission(  # type: ignore[attr-defined]
            tx,
            spec=spec,
            subject=owner,
            allowance=allowance,
            operation=operation,
            top_level=parent_workload_id is None and schedulable and coordination_kind is None and not depends_on,
            holds_capacity=coordination_kind is None,
        )
        held = verdict is not None and verdict.action == "hold"
        if training_output is not None and training_output.expired(s.utcnow()):
            raise s.ConflictError("Training evaluation approval expired during admission")
        workload_id = s._new_id("wl")
        workload = s.WorkloadRecord(
            id=workload_id,
            org_id=org_id,
            project_id=project_id,
            spec=self.result_spec_for_generation(spec, workload_id=workload_id, generation=1),
            created_by=owner,
            resolved_pool_id=resolved_pool_id,
            training_output=training_output,
            parent_workload_id=parent_workload_id,
            schedulable=schedulable and not held,
            coordination_kind=coordination_kind,
            depends_on=depends_on,
            **({"scheduling_reason": verdict.reason} if held and verdict is not None else {}),
        )
        await self._put_workload_keeping_references(tx, workload)
        await self._bind_idempotency(tx, scope, operation, key, fingerprint, workload)
        await self._audit(tx, principal, workload, "workload.submitted", new_state=workload.state.value)
        if held and verdict is not None:
            await self._hold_for_approval(tx, principal, workload, verdict)  # type: ignore[attr-defined]
        return workload, False

    @staticmethod
    def referenced_artifact_uris(spec: s.WorkloadDefinition) -> tuple[str, ...]:
        """Return every managed artifact URI claimed by ``spec``."""
        candidates: tuple[str | None, ...] = (spec.workspace.uri,) if spec.workspace is not None else ()
        if isinstance(spec.execution, s.rec.CallableExecution):
            candidates += (spec.execution.artifact_uri, spec.execution.workspace_uri, spec.execution.result_uri)
        return tuple(dict.fromkeys(uri for uri in candidates if uri and s.art.is_managed_uri(uri)))

    async def _put_workload_keeping_references(self, tx, workload: s.WorkloadRecord) -> None:
        await tx.put_workload(workload)
        uris = self.referenced_artifact_uris(workload.spec)
        if workload.training_output is not None:
            uris += (manifest_uri(workload.training_output),)
        for uri in uris:
            art = await tx.get_managed_artifact(workload.org_id, workload.project_id, uri)
            if art is not None and art.state is not s.ManagedArtifactState.ACTIVE:
                raise s.ConflictError(
                    f"managed artifact {uri!r} is {art.state.value}; retry after lifecycle reconciliation"
                )
            ref = s.rec.ArtifactReferenceRecord(
                id=s.rec.artifact_reference_id(workload.org_id, workload.project_id, uri, workload.id),
                uri=uri,
                workload_id=workload.id,
                org_id=workload.org_id,
                project_id=workload.project_id,
            )
            await tx.put_artifact_reference(ref)

    async def _release_artifact_references(self, tx, workload: s.WorkloadRecord, *, now: s.datetime) -> None:
        for ref in await tx.list_artifact_references(
            org_id=workload.org_id, project_id=workload.project_id, workload_id=workload.id, active_only=True
        ):
            await tx.put_artifact_reference(ref.model_copy(update={"released_at": now}))

    @staticmethod
    def _validate_workload_policy(spec: s.WorkloadDefinition, policy: s.PolicyRecord) -> None:
        if spec.intra_band_priority > policy.max_priority:
            raise s.InputError(f"intra-band priority exceeds project maximum {policy.max_priority}")
        if spec.provider and policy.allowed_providers and spec.provider not in policy.allowed_providers:
            raise s.InputError(f"provider {spec.provider!r} is not allowed by project policy")
        if spec.region and policy.allowed_regions and spec.region not in policy.allowed_regions:
            raise s.InputError(f"region {spec.region!r} is not allowed by project policy")
        if policy.allowed_capacity_classes:
            for cc in spec.capacity_class_portfolio:
                if cc.value not in policy.allowed_capacity_classes:
                    raise s.InputError(f"capacity class {cc.value!r} is not allowed by project policy")
        if spec.accelerator_type and spec.accelerator_type in policy.denied_accelerator_types:
            raise s.InputError(f"accelerator type {spec.accelerator_type!r} is denied by project policy")

    async def list_workloads(
        self, principal: s.Principal, *, org_id: str, project_id: str, state: s.WorkloadState | None = None
    ) -> list[s.WorkloadRecord]:
        self._auth(principal, s.Permission.READ, org_id, project_id)
        async with self._read_session() as tx:
            return await tx.list_workloads(org_id=org_id, project_id=project_id, state=state)

    def _is_team_submitter_owner(self, principal: s.Principal, workload: s.WorkloadRecord) -> bool:
        return (
            self.governance_enabled
            and workload.created_by == principal.subject
            and self._allows(principal, s.Permission.SUBMIT, workload.org_id, workload.project_id)
        )

    async def get_workload(
        self, principal: s.Principal, workload_id: str, *, for_status: bool = False
    ) -> s.WorkloadRecord:
        async with self._read_session() as tx:
            wl = await self._require_workload(tx, workload_id)
            if not (for_status and self._is_team_submitter_owner(principal, wl)):
                self._auth(principal, s.Permission.READ, wl.org_id, wl.project_id)
            return wl

    async def authorize_result_download(
        self, principal: s.Principal, *, org_id: str, project_id: str, result_id: str
    ) -> None:
        if self._allows(principal, s.Permission.READ, org_id, project_id):
            return
        if self.governance_enabled and self._allows(principal, s.Permission.SUBMIT, org_id, project_id):
            wl_id, _, gen = result_id.rpartition("-g")
            if wl_id and gen.isdecimal():
                async with self._read_session() as tx:
                    wl = await tx.get_workload(wl_id)
                    if (
                        wl is not None
                        and (wl.org_id, wl.project_id) == (org_id, project_id)
                        and self._is_team_submitter_owner(principal, wl)
                        and str(wl.generation) == gen
                        and isinstance(wl.spec.execution, s.rec.CallableExecution)
                        and wl.spec.execution.result_uri == s.art.result_uri(result_id)
                    ):
                        return
        raise s.AuthorizationError("not authorized to download this managed result")
