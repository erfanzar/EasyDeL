# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s


class ExpansionMixin:
    """Transactional expansion operations (batch, DAG, and gang groups)."""

    async def _auth_expansion(self, principal, org_id: str, project_id: str, specs) -> None:
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        for spec in specs:
            await self._authorize_callable_spec(spec, org_id=org_id, project_id=project_id)

    @staticmethod
    def _expansion_key_fp(
        idempotency_key: str, n_children: int, org_id: str, project_id: str, **extra
    ) -> tuple[str, str]:
        key = s._validate_idempotency_key(idempotency_key)
        s._validate_idempotency_key(s.batch_svc.child_idempotency_key(key, max(n_children - 1, 0)))
        return key, s._fingerprint({"org_id": org_id, "project_id": project_id, **extra})

    async def _store_coord(self, tx, principal, org_id, project_id, spec, op, key, fp, kind):
        return await self._store_workload(
            tx,
            principal,
            org_id=org_id,
            project_id=project_id,
            spec=spec,
            operation=op,
            key=key,
            fingerprint=fp,
            schedulable=False,
            coordination_kind=kind,
        )

    async def _store_child(self, tx, principal, parent, op_key, spec, fp_item, *, schedulable=False, depends_on=()):
        op, key, idx = op_key
        child, _ = await self._store_workload(
            tx,
            principal,
            org_id=parent.org_id,
            project_id=parent.project_id,
            spec=spec,
            operation=op,
            key=s.batch_svc.child_idempotency_key(key, idx),
            fingerprint=s._fingerprint({"parent": parent.id, fp_item[0]: fp_item[1]}),
            parent_workload_id=parent.id,
            schedulable=schedulable,
            depends_on=depends_on,
        )
        return child

    async def submit_batch(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        template: s.WorkloadDefinition,
        count: int,
        idempotency_key: str,
        name_prefix: str = "",
        max_fan_out: int = s.batch_svc.DEFAULT_MAX_FAN_OUT,
    ) -> tuple[s.WorkloadRecord, list[s.WorkloadRecord]]:
        """Create one coordinator workload plus ``count`` child task workloads atomically."""
        await self._auth_expansion(principal, org_id, project_id, (template,))
        tasks = s.batch_svc.expand(
            s.batch_svc.BatchRequest(template=template, count=count, name_prefix=name_prefix), max_fan_out=max_fan_out
        )
        key, fp = self._expansion_key_fp(
            idempotency_key,
            count,
            org_id,
            project_id,
            template=template.model_dump(mode="json"),
            count=count,
            name_prefix=name_prefix,
            max_fan_out=max_fan_out,
        )
        async with self.repository.transaction() as tx:
            coord_spec = template.model_copy(update={"name": name_prefix or template.name})
            parent, replayed = await self._store_coord(
                tx, principal, org_id, project_id, coord_spec, "workload.batch", key, fp, s.rec.CoordinationKind.BATCH
            )
            if replayed:
                rows = [
                    c
                    for c in await tx.list_child_workloads(parent.id)
                    if s.batch_svc.task_index(c.spec.environment) >= 0
                ]
                return parent, sorted(rows, key=lambda c: s.batch_svc.task_index(c.spec.environment))
            plan = await self._plan_expansion(tx, org_id, project_id, template, count, max_fan_out, "batch")
            children = [
                await self._store_child(
                    tx,
                    principal,
                    parent,
                    ("workload.batch_task", key, i),
                    task,
                    ("index", i),
                    schedulable=i < plan.admitted_now,
                )
                for i, task in enumerate(tasks)
            ]
            await self._record_expansion_admission(tx, parent, plan, s.rec.CoordinationKind.BATCH, len(children))
            return parent, children

    async def submit_dag(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        nodes: s.tp.Sequence[s.DagNode],
        idempotency_key: str,
        name_prefix: str = "",
        max_fan_out: int = s.batch_svc.DEFAULT_MAX_FAN_OUT,
    ) -> tuple[s.WorkloadRecord, list[s.WorkloadRecord]]:
        """Create one coordinator plus dependency-gated stage nodes in topological order."""
        await self._auth_expansion(principal, org_id, project_id, (n.template for n in nodes))
        order = s.dag_validate(nodes, max_fan_out=max_fan_out)
        by_name = {n.name: n for n in nodes}
        node_fp = [
            {"name": n.name, "depends_on": sorted(n.depends_on), "template": n.template.model_dump(mode="json")}
            for n in sorted(nodes, key=lambda n: n.name)
        ]
        key, fp = self._expansion_key_fp(
            idempotency_key,
            len(nodes),
            org_id,
            project_id,
            name_prefix=name_prefix,
            max_fan_out=max_fan_out,
            nodes=node_fp,
        )
        async with self.repository.transaction() as tx:
            coord_spec = by_name[order[0]].template.model_copy(update={"name": name_prefix or "dag"})
            parent, replayed = await self._store_coord(
                tx, principal, org_id, project_id, coord_spec, "workload.dag", key, fp, s.rec.CoordinationKind.DAG
            )
            if replayed:
                return parent, sorted(await tx.list_child_workloads(parent.id), key=lambda c: c.spec.name)
            s.exp_svc.plan_expansion(len(nodes), limits=s.replace(self.expansion_limits, wave_size=0), subject="DAG")
            roots = tuple(n for n in order if not by_name[n].depends_on)
            plan = await self._plan_expansion(
                tx,
                org_id,
                project_id,
                by_name[roots[0] if roots else order[0]].template,
                max(len(order), 1),
                max_fan_out,
                "DAG",
            )
            ids_by_name = {}
            children = []
            admitted_roots = 0
            for idx, name in enumerate(order):
                node = by_name[name]
                preds = tuple(ids_by_name[p] for p in node.depends_on)
                sched = not preds and admitted_roots < plan.admitted_now
                admitted_roots += int(not preds)
                spec = node.template.model_copy(update={"name": f"{name_prefix or 'dag'}-{name}"})
                child = await self._store_child(
                    tx,
                    principal,
                    parent,
                    ("workload.dag_node", key, idx),
                    spec,
                    ("node", name),
                    schedulable=sched,
                    depends_on=preds,
                )
                ids_by_name[name] = child.id
                children.append(child)
            await self._record_expansion_admission(tx, parent, plan, s.rec.CoordinationKind.DAG, len(order))
            return parent, children

    async def submit_group(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        roles: s.tp.Sequence[s.groups_svc.GroupRole],
        idempotency_key: str,
        name_prefix: str = "",
        max_members: int = s.groups_svc.MAX_GROUP_MEMBERS,
    ) -> tuple[s.WorkloadRecord, list[s.WorkloadRecord]]:
        """Create one coordinator plus co-scheduled role replicas gated with ``schedulable=False``."""
        await self._auth_expansion(principal, org_id, project_id, (r.template for r in roles))
        members = s.groups_svc.validate(roles, max_members=max_members)
        names = s.groups_svc.member_names(roles, prefix=name_prefix)
        templates = [r.template for r in roles for _ in range(r.count)]
        role_fp = [
            {"name": r.name, "count": r.count, "template": r.template.model_dump(mode="json")}
            for r in sorted(roles, key=lambda r: r.name)
        ]
        key, fp = self._expansion_key_fp(
            idempotency_key, members, org_id, project_id, name_prefix=name_prefix, max_members=max_members, roles=role_fp
        )
        async with self.repository.transaction() as tx:
            coord_spec = templates[0].model_copy(update={"name": name_prefix or "group"})
            parent, replayed = await self._store_coord(
                tx, principal, org_id, project_id, coord_spec, "workload.group", key, fp, s.rec.CoordinationKind.GROUP
            )
            if replayed:
                return parent, sorted(await tx.list_child_workloads(parent.id), key=lambda c: c.spec.name)
            s.exp_svc.plan_expansion(members, limits=s.replace(self.expansion_limits, wave_size=0), subject="group")
            children = [
                await self._store_child(
                    tx,
                    principal,
                    parent,
                    ("workload.group_member", key, idx),
                    tmpl.model_copy(update={"name": name}),
                    ("member", name),
                )
                for idx, (name, tmpl) in enumerate(zip(names, templates, strict=True))
            ]
            return parent, children

    async def _plan_expansion(
        self, tx, org_id, project_id, spec, requested: int, requested_ceiling, subject: str
    ) -> s.exp_svc.AdmissionPlan:
        headroom = None
        if self.expansion_limits.wave_size > 0:
            quota = next(
                (
                    r
                    for r in await tx.list_quotas(org_id=org_id, project_id=project_id)
                    if r.project_id == project_id and r.principal_id is None
                ),
                None,
            )
            if quota is not None:
                constrained = set(quota.constrained_resources)
                limits = {k: v for k, v in s.resource_quantities(quota.limits).items() if k in constrained}
                usage: dict[str, float] = {}
                for ls in await tx.list_leases(org_id=org_id, project_id=project_id):
                    if ls.state in s.ACTIVE_LEASE_STATES:
                        for k, v in s.resource_quantities(ls.resources.per_replica).items():
                            usage[k] = usage.get(k, 0.0) + v * ls.resources.replicas
                scale = float(spec.gang.replicas) * (
                    float(spec.worker_count)
                    if spec.worker_resource_scope is s.rec.WorkerResourceScope.PER_WORKER
                    else 1.0
                )
                demand = {k: v * scale for k, v in s.resource_quantities(spec.gang.per_replica).items() if v}
                headroom = s.exp_svc.quota_headroom_children(limits, usage, demand)
        return s.exp_svc.plan_expansion(
            requested,
            limits=self.expansion_limits,
            requested_ceiling=requested_ceiling,
            quota_headroom=headroom,
            subject=subject,
        )

    @staticmethod
    async def _record_expansion_admission(tx, coord, plan, kind, governed: int) -> None:
        if plan.mode is not s.rec.ExpansionMode.WAVES or governed < 1:
            return
        now = s.utcnow()
        rec = s.rec.ExpansionAdmissionRecord(
            id=s.rec.expansion_admission_id(coord.id),
            workload_id=coord.id,
            org_id=coord.org_id,
            project_id=coord.project_id,
            kind=kind,
            total_children=governed,
            wave_size=min(plan.wave_size, governed),
            released_children=min(plan.admitted_now, governed),
            ceiling=plan.ceiling,
            mode=plan.mode,
            state=s.rec.ExpansionAdmissionState.ADMITTING,
            created_at=now,
            updated_at=now,
        )
        await tx.put_expansion_admission(rec)

    async def get_expansion_admission(
        self, principal: s.Principal, workload_id: str
    ) -> s.rec.ExpansionAdmissionRecord | None:
        """Return the durable admission plan one expansion was accepted under, if any."""
        async with self._read_session() as tx:
            await self._require_readable_workload(tx, principal, workload_id)
            return await tx.get_expansion_admission(workload_id)

    async def place_group_atomically(
        self, principal: s.Principal, *, coordinator_id: str, lease_ttl_s: int
    ) -> tuple[str, ...]:
        """Lease every member of one heterogeneous group in one transaction, or none."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        if self.scheduler is None:
            raise s.InputError("a scheduling service is not configured")
        async with self.repository.transaction() as tx:
            coord = await tx.get_workload(coordinator_id)
            if (
                coord is None
                or coord.coordination_kind is not s.rec.CoordinationKind.GROUP
                or coord.state is not s.WorkloadState.PENDING
            ):
                return ()
            members = await tx.list_child_workloads(coord.id)
            if not members or any(
                m.state is not s.WorkloadState.PENDING
                or m.schedulable
                or m.preemption_id is not None
                or m.lease_id is not None
                for m in members
            ):
                return ()
            await self._lock_admission_scope(tx, coord.org_id, coord.project_id)
            wanted = {m.id for m in members}
            result, cells = await self._schedule_for_group(tx, wanted)
            placements = {p.workload_id: p for p in result.placements}
            if not wanted <= set(placements):
                return ()
            for cell_id in sorted({c.cell_id for m in members for c in placements[m.id].all_leases}):
                if (current := await tx.get_cell(cell_id)) is None or current != cells.get(cell_id):
                    return ()
                cells[cell_id] = current
            now = s.utcnow()
            expires_at = now + s.timedelta(seconds=lease_ttl_s)
            proposals = []
            for member in sorted(members, key=lambda r: r.spec.name):
                proposed = placements[member.id].all_leases
                gid = (
                    s.stable_id("pod_group", member.id, member.attempt, member.generation) if len(proposed) > 1 else None
                )
                records = []
                for idx, cand in enumerate(proposed):
                    cell = cells.get(cand.cell_id)
                    if cell is None or cell.state is not s.CellState.READY:
                        return ()
                    try:
                        await self._require_no_asset_eviction(tx, member, cell)
                    except s.ConflictError:
                        return ()
                    self._require_autoscale_request_ownership(cell, member.id)
                    extra = {
                        "fencing_token": s.secrets.token_urlsafe(32),
                        "group_id": gid,
                        "group_index": idx if gid is not None else 0,
                    }
                    records.append(self._lease_from_proposal(member, cand, cell, expires_at, **extra))
                proposals.append((member, tuple(records)))
            for member, records in proposals:
                ev = {"group_id": coord.id, "members": len(members), "lease_id": records[0].id}
                await self._commit_leased_workload(
                    tx, principal, member, records, cells, now=now, action="workload.group_placed", wl_payload=ev
                )
            return tuple(m.id for m, _ in proposals)

    async def list_child_workloads(self, principal: s.Principal, workload_id: str) -> list[s.WorkloadRecord]:
        """Return direct children of one workload, with batch tasks ordered by task index."""
        async with self._read_session() as tx:
            await self._require_readable_workload(tx, principal, workload_id)
            children = await tx.list_child_workloads(workload_id)
        return sorted(children, key=lambda c: (s.batch_svc.task_index(c.spec.environment), c.id))
