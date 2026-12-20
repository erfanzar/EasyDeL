# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s


class ChildSubmissionMixin:
    """Transactional child and service-replica submission operations."""

    async def submit_child_workload(
        self,
        *,
        parent: s.WorkloadRecord,
        spec: s.WorkloadDefinition,
        idempotency_key: str,
        expected_parent_generation: int | None = None,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Admit a workload submitted by a running job inheriting its parent's scope and identity."""
        return await self._admit_child_workload(parent, spec, idempotency_key, expected_parent_generation, False)

    async def _submit_service_replica(
        self, *, parent: s.WorkloadRecord, spec: s.WorkloadDefinition, idempotency_key: str
    ):
        return await self._admit_child_workload(parent, spec, idempotency_key, parent.generation, True)

    @staticmethod
    def _require_child_authority(parent: s.WorkloadRecord, spec: s.WorkloadDefinition, service_replica: bool) -> None:
        if not service_replica:
            if not parent.spec.can_submit_children:
                raise s.AuthorizationError(f"workload {parent.id!r} was not submitted with can_submit_children")
            return
        policy = s.service_policy(parent.spec.metadata)
        if parent.coordination_kind is not s.rec.CoordinationKind.SERVICE or parent.schedulable or policy is None:
            raise s.AuthorizationError(f"workload {parent.id!r} is not an inert service coordinator")
        meta = {k: v for k, v in parent.spec.metadata.items() if not k.startswith("eyvan.service/")}
        expected = parent.spec.model_copy(
            update={
                "metadata": {**meta, s.svc_ops.CHILD_REVISION: policy.revision},
                "max_retries": 0,
                "max_failure_retries": 0,
            }
        )
        if spec != expected:
            raise s.ConflictError(f"service {parent.id!r} replica no longer matches its current template")

    async def _admit_child_workload(
        self, parent, spec, idempotency_key: str, expected_parent_generation, service_replica: bool
    ):
        self._require_child_authority(parent, spec, service_replica)
        await self._authorize_callable_spec(spec, org_id=parent.org_id, project_id=parent.project_id)
        if parent.state in s.TERMINAL_WORKLOAD_STATES or parent.state is s.WorkloadState.CANCELLING:
            raise s.ConflictError(f"workload {parent.id!r} is {parent.state.value}; it cannot gain new children")
        scoped_key, fp = self._idemp_key_fp(f"{parent.id}:{idempotency_key}", spec)
        scope = s._scope(parent.org_id, parent.project_id)
        async with self.repository.transaction() as tx:
            current = await self._require_live_parent(
                tx,
                parent.id,
                parent.org_id,
                parent.project_id,
                expected_generation=expected_parent_generation,
                after_scope_check=lambda cur: self._require_child_authority(cur, spec, service_replica),
            )
            await s.require_unreviewed_workload(tx, current)
            if (
                replayed := await self._replayed_workload(tx, scope, "workload.submit_child", scoped_key, fp)
            ) is not None:
                return replayed, True

            async def _parent_of(wid: str):
                rec = await tx.get_workload(wid)
                return (
                    None
                    if rec is None or rec.parent_workload_id is None
                    else await tx.get_workload(rec.parent_workload_id)
                )

            if (depth := await s.subjobs_svc.parent_depth(parent.id, _parent_of)) + 1 >= (
                lim := s.subjobs_svc.MAX_JOB_TREE_DEPTH
            ):
                raise s.subjobs_svc.JobTreeTooDeepError(
                    f"workload {parent.id!r} is already {depth} levels deep; a child would exceed {lim}"
                )
            live = [c for c in await tx.list_child_workloads(parent.id) if c.state not in s.TERMINAL_WORKLOAD_STATES]
            if len(live) >= s.subjobs_svc.MAX_LIVE_CHILDREN:
                raise s.subjobs_svc.JobTreeTooWideError(
                    f"workload {parent.id!r} already has {len(live)} live children; "
                    f"at most {s.subjobs_svc.MAX_LIVE_CHILDREN} may run at once"
                )
            return await self._store_workload(
                tx,
                s.Principal(subject=f"workload:{parent.id}", grants=()),
                org_id=parent.org_id,
                project_id=parent.project_id,
                spec=spec,
                operation="workload.submit_child",
                key=scoped_key,
                fingerprint=fp,
                parent_workload_id=parent.id,
                expected_parent_generation=expected_parent_generation,
                created_by=parent.created_by,
            )
