# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Project-scoped evaluation history and exact workload reconciliation."""

from __future__ import annotations

import typing as tp

from eyvan import records as rec
from eyvan.server.service import _workflow_helpers as wh
from eyvan.server.service._control_plane import shared as s


class EvaluationsMixin:
    if tp.TYPE_CHECKING:
        repository: s.Repository
        authorizer: s.Authorizer

    async def _workflow_operation_target(
        self,
        tx: s.RepositorySession,
        principal: rec.Principal,
        org_id: str,
        project_id: str,
        operation: str,
        key: str,
    ) -> dict[str, object] | None:
        """Recover only this actor's durable, currently visible workflow admission.

        The caller normalizes the key, refreshes the principal and authorizes
        project READ. No replay, rendering, admission or persistence happens here.
        """
        if operation == "launch_workflow":
            durable_operation, resource_type = "workflow.launch", "workflow_launch"
        elif operation == "start_evaluation":
            durable_operation, resource_type = "evaluation.kickoff", "evaluation_kickoff"
        else:
            return None
        scope = s._scope(org_id, project_id)
        prior = await tx.get_idempotency(scope, durable_operation, key)
        if not isinstance(prior, rec.IdempotencyRecord) or (
            prior.scope,
            prior.operation,
            prior.key,
            prior.resource_type,
        ) != (scope, durable_operation, key, resource_type):
            return None
        wl = await tx.get_workload(prior.resource_id)
        if (
            not isinstance(wl, rec.WorkloadRecord)
            or (wl.id, wl.org_id, wl.project_id, wl.created_by)
            != (prior.resource_id, org_id, project_id, principal.subject)
            or not self.authorizer.allows(principal, rec.Permission.READ, org_id=org_id, project_id=project_id)
        ):
            return None
        meta = wl.spec.metadata
        if operation == "start_evaluation" and meta.get("eyvan.eval_kickoff") != "true":
            return None
        visible_workflow = wh.visible_workflow_lookup(tx, self.authorizer, principal, org_id, project_id)
        result: dict[str, object] = {"workload_id": wl.id, "state": wl.state.value}
        workflow_id = meta.get("eyvan.workflow_id")
        launch = await tx.get_workflow_launch_by_workload(wl.id)
        # A saved workflow requires the entire launch chain. Metadata alone is
        # never proof, and a missing/hidden target must not degrade to a bare ID.
        if (
            operation == "launch_workflow"
            or workflow_id
            or launch is not None
            or any(name in meta for name in ("eyvan.workflow_id", "eyvan.workflow_launch_id", "eyvan.workflow_version"))
        ):
            if (
                not isinstance(launch, rec.WorkflowLaunchRecord)
                or (launch.org_id, launch.project_id, launch.launched_by, launch.workload_id)
                != (org_id, project_id, principal.subject, wl.id)
                or launch.workflow_id != workflow_id
                or launch.id != meta.get("eyvan.workflow_launch_id")
                or str(launch.workflow_version) != meta.get("eyvan.workflow_version")
            ):
                return None
            target = await visible_workflow(workflow_id)
            if not isinstance(target, rec.WorkflowRecord) or target.id != workflow_id:
                return None
            revision = await tx.get_workflow_revision(target.id, launch.workflow_version)
            if not isinstance(revision, rec.WorkflowRevisionRecord) or (revision.workflow_id, revision.version) != (
                target.id,
                launch.workflow_version,
            ):
                return None
            result.update(workflow_id=target.id, launch_id=launch.id)
        source_id = meta.get("eyvan.inference_workflow_id")
        source_version = meta.get("eyvan.inference_workflow_version", "")
        if source_id is not None or "eyvan.inference_workflow_version" in meta:
            source = await visible_workflow(source_id)
            if (
                not isinstance(source, rec.WorkflowRecord)
                or source.id != source_id
                or not source_version.isascii()
                or not source_version.isdecimal()
                or len(source_version) > 18
                or int(source_version) < 1
            ):
                return None
            revision = await tx.get_workflow_revision(source.id, int(source_version))
            if not isinstance(revision, rec.WorkflowRevisionRecord) or (revision.workflow_id, str(revision.version)) != (
                source.id,
                source_version,
            ):
                return None
            result["inference_workflow_id"] = source.id
        return result

    async def get_evaluation_run(
        self, principal: rec.Principal, *, org_id: str, project_id: str, workload_id: str
    ) -> wh.EvaluationRunRow:
        rows, _ = await self._evaluation_rows(principal, org_id, project_id, limit=1, workload_id=workload_id)
        if not rows:
            raise s.NotFoundError("Evaluation not found in this project")
        return rows[0]

    async def list_evaluation_runs(
        self, principal: rec.Principal, *, org_id: str, project_id: str, limit: int = 50
    ) -> tuple[list[wh.EvaluationRunRow], int]:
        return await self._evaluation_rows(principal, org_id, project_id, limit=limit)

    async def _evaluation_rows(
        self, principal: rec.Principal, org_id: str, project_id: str, *, limit: int, workload_id: str | None = None
    ) -> tuple[list[wh.EvaluationRunRow], int]:
        self.authorizer.require(principal, rec.Permission.READ, org_id=org_id, project_id=project_id)
        if not 1 <= limit <= 200:
            raise s.InputError("limit must be between 1 and 200")
        now = rec.utcnow()
        async with s.read_view(self.repository) as tx:
            visible_workflow = wh.visible_workflow_lookup(tx, self.authorizer, principal, org_id, project_id)
            pools: dict[str, rec.CapacityPoolRecord | None] = {}
            revisions: dict[tuple[str, int], rec.WorkflowRevisionRecord | None] = {}

            async def revision_of(
                workflow: rec.WorkflowRecord | None, meta: tp.Mapping[str, str], key: str
            ) -> rec.WorkflowRevisionRecord | None:
                """Read the revision a workload ran, only through a workflow this caller can see."""
                if workflow is None:
                    return None
                ref = (workflow.id, wh.metadata_version(meta, key) or workflow.latest_version)
                if ref not in revisions:
                    revisions[ref] = await tx.get_workflow_revision(*ref)
                return revisions[ref]

            if workload_id is not None:
                target = await tx.get_workload(workload_id)
                if target is None or (target.org_id, target.project_id) != (org_id, project_id):
                    return [], 0
                candidates = [target]
            else:
                candidates = sorted(
                    await tx.list_workloads(org_id=org_id, project_id=project_id),
                    key=lambda w: (wh.aware_utc(w.created_at), w.id),
                    reverse=True,
                )
            rows: list[wh.EvaluationRunRow] = []
            count = 0
            for wl in candidates:
                meta = wl.spec.metadata
                linked = await visible_workflow(meta.get("eyvan.workflow_id"))
                if not wh.is_eval_workload(wl, linked):
                    continue
                count += 1
                if count > limit:
                    continue
                launch = await tx.get_workflow_launch_by_workload(wl.id)
                pid = meta.get("eyvan_pool") if (launch is None or not launch.fleet or not launch.shape) else None
                if pid and pid not in pools:
                    pool = await tx.get_capacity_pool(pid)
                    pools[pid] = pool if pool and pool.owner_org_id in (None, org_id) else None
                inf_id = meta.get("eyvan.inference_workflow_id") or None
                source = await visible_workflow(inf_id)
                benches = tuple(b.strip() for b in meta.get("eyvan.eval_benchmarks", "").split(",") if b.strip())
                model = meta.get("eyvan.eval_model") or None
                if (rev := await revision_of(linked, meta, "eyvan.workflow_version")) is not None:
                    benches = benches or wh.extract_eval_benchmarks_from_config(rev.elarge_config)
                    model = model or wh.extract_model_name_from_config(rev.elarge_config)
                if model is None:
                    rev = await revision_of(source, meta, "eyvan.inference_workflow_version")
                    model = wh.extract_model_name_from_config(rev.elarge_config) if rev is not None else None
                rows.append(
                    wh.build_eval_run_row(
                        wl,
                        await tx.list_leases(workload_id=wl.id),
                        launch,
                        pools.get(pid) if pid else None,
                        inf_id,
                        source.name if source else None,
                        benches,
                        model,
                        now,
                    )
                )
            return rows, count
