# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s


class SubmissionMixin:
    """Transactional workload and pool-workload submission operations."""

    async def submit_workload(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        spec: s.WorkloadDefinition,
        idempotency_key: str,
        parent_workload_id: str | None = None,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Create a workload or replay the resource bound to the same request key."""
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        await self._authorize_callable_spec(spec, org_id=org_id, project_id=project_id)
        # Fingerprint before locality enrichment so fleet history never turns replays into conflicts.
        fp_data = {
            "org_id": org_id,
            "project_id": project_id,
            "spec": spec.model_dump(mode="json"),
            "parent_workload_id": parent_workload_id,
        }
        key, fp = self._idemp_key_fp(idempotency_key, fp_data)
        spec = await self.resolve_locality_preferences(spec)
        async with self.repository.transaction() as tx:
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
        **options: s.tp.Any,
    ) -> tuple[s.WorkloadRecord, bool]:
        """Queue one command on a logical fleet node type, deriving placement intent."""
        opts = self._parse_pool_opts(options, allow_workspace=True)
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        if opts["tpu_chips"] is not None and pods != 1:
            raise s.InputError("a TPU chip request runs on one host; it cannot be combined with pods > 1")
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
        subject = f"fleet node type {fleet_name}/{node_type}"
        async with self.repository.transaction() as tx:
            if (replayed := await self._replayed_workload(tx, scope, op, key, fp)) is not None:
                return replayed, True
            fleet_pools = await tx.list_capacity_pools(fleet_name=fleet_name)
            matching = [p for p in fleet_pools if p.enabled and p.node_type == node_type] or [
                p for p in fleet_pools if p.enabled and p.accelerator_type == node_type
            ]
            if not matching:
                raise s.NotFoundError(f"{subject} was not found")
            if zone is not None:
                if not (pinned := [p for p in matching if p.zone == zone]):
                    avail = sorted({p.zone for p in matching if p.zone is not None})
                    detail = f"; it has pools in {', '.join(avail)}" if avail else ""
                    raise s.NotFoundError(f"{subject} has no pool in zone {zone}{detail}")
                matching = pinned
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
            meta = (org_id, project_id, fleet_name, f"{fleet_name}/{node_type}", op, key, fp)
            return await self._store_pinned_pool_workload(
                tx, principal, pool, (alt_ids, alt_templates), s.rec.CommandExecution(command=command), pods, opts, meta
            )
