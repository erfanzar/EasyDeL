# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Transactional control-plane operations for EasyDeL workflows."""

from __future__ import annotations

import copy
import typing as tp
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from eyvan import records as rec
from eyvan.assistant_knowledge.security import DEFAULT_ALLOWED_GIT_HOSTS, DnsResolver
from eyvan.server.persistence.base import Repository, RepositorySession
from eyvan.server.service import _workflow_helpers as _wh
from eyvan.server.service._control_plane import shared as _sh
from eyvan.server.service._training_output import TrainingHandoff, prepare_handoff
from eyvan.server.service._workflow_helpers import (
    _UNSET,
    RefResolverFn,
    WorkflowDetailView,
    WorkflowLaunchEnrichment,
    WorkflowSummaryItem,
)
from eyvan.server.service.authz import Authorizer


@dataclass(frozen=True, slots=True)
class EvaluationPlan:
    launch: _wh.LaunchPlan
    workflow: rec.WorkflowRecord | None
    revision: rec.WorkflowRevisionRecord | None
    handoff: TrainingHandoff | None
    transport_key: str | None
    replay_only: bool = False


class WorkflowsMixin:
    """Transactional control-plane operations for saved EasyDeL workflows."""

    if tp.TYPE_CHECKING:
        repository: Repository
        authorizer: Authorizer
        allowed_git_hosts: tuple[str, ...]
        ref_resolver: RefResolverFn | None
        dns_resolver: DnsResolver | None
        training_handoff_enabled: bool
        approved_evaluation_endpoints: frozenset[tuple[str, str, str, str]]

        async def read_managed_artifact(
            self, *, org_id: str, project_id: str, uri: str, record_access: bool = True, preview: bool = False
        ) -> bytes: ...

        async def _require_registered_scope(
            self, tx: RepositorySession, org_id: str, project_id: str | None
        ) -> None: ...
        async def submit_pool_workload(
            self, principal: rec.Principal, **kwargs: tp.Any
        ) -> tuple[rec.WorkloadRecord, bool]: ...

    def _allowed_git_hosts(self) -> tuple[str, ...]:
        hosts = getattr(self, "allowed_git_hosts", DEFAULT_ALLOWED_GIT_HOSTS)
        return tuple(hosts) if hosts else DEFAULT_ALLOWED_GIT_HOSTS

    def _require_scope_access(self, principal: rec.Principal, *, org_id: str | None, project_id: str | None) -> None:
        if org_id is not None and project_id is not None:
            if not (
                self.authorizer.allows(principal, rec.Permission.READ, org_id=org_id, project_id=project_id)
                or self.authorizer.allows(principal, rec.Permission.SUBMIT, org_id=org_id, project_id=project_id)
            ):
                raise _sh.AuthorizationError(f"{principal.subject!r} lacks access for {org_id}/{project_id}")
            return
        if org_id is None and project_id is not None:
            raise _sh.InputError("org_id is required when project_id is provided")
        if org_id is not None:
            if not _wh.has_scope_permission(self.authorizer, principal, org_id=org_id):
                raise _sh.AuthorizationError(f"{principal.subject!r} lacks access for organization {org_id!r}")
            return
        if not _wh.has_any_active_permission(self.authorizer, principal):
            raise _sh.AuthorizationError(f"{principal.subject!r} holds no active Eyvan permissions")

    async def _wf_load_visible(
        self,
        tx: RepositorySession,
        principal: rec.Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        manage_verb: str | None = None,
    ) -> rec.WorkflowRecord:
        wf = await tx.get_workflow(workflow_id)
        if (
            wf is None
            or (org_id is not None and wf.org_id != org_id)
            or (project_id is not None and wf.project_id != project_id)
            or not _wh.can_view_workflow(self.authorizer, principal, wf)
        ):
            raise _sh.NotFoundError(f"workflow {workflow_id!r} not found")
        if manage_verb is not None and not _wh.can_manage_workflow(self.authorizer, principal, wf):
            raise _sh.AuthorizationError(
                f"{principal.subject!r} is not allowed to {manage_verb} workflow {workflow_id!r}"
            )
        return wf

    @staticmethod
    async def _wf_require_rev(
        tx: RepositorySession, workflow_id: str, version: int, prefix: str = ""
    ) -> rec.WorkflowRevisionRecord:
        if (rev := await tx.get_workflow_revision(workflow_id, version)) is None:
            raise _sh.NotFoundError(f"{prefix}workflow {workflow_id!r} revision {version} not found")
        return rev

    @staticmethod
    async def _wf_check_idem(
        tx: RepositorySession, scope: str, op: str, key: str | None, fp: str
    ) -> rec.IdempotencyRecord | None:
        if key is None or (prior := await tx.get_idempotency(scope, op, key)) is None:
            return None
        if prior.fingerprint != fp:
            raise _sh.ConflictError("Idempotency-Key was already used with a different request")
        return prior

    @staticmethod
    async def _wf_save_new(
        tx: RepositorySession,
        actor: str,
        wf: rec.WorkflowRecord,
        rev: rec.WorkflowRevisionRecord,
        action: str,
        payload: dict[str, tp.Any],
    ) -> None:
        await tx.put_workflow(wf)
        await tx.put_workflow_revision(rev)
        await tx.append_event(_wh.workflow_event(actor, wf, action, payload))

    @staticmethod
    async def _wf_put_idem(
        tx: RepositorySession,
        scope: str,
        op: str,
        key: str | None,
        fp: str,
        rtype: str,
        rid: str,
        *,
        default_name: str | None = None,
        default_inference_version: int | None = None,
    ) -> None:
        if key is not None:
            # Another launch can finish while we resolve refs. Never let a
            # first-writer-wins receipt silently orphan a second admission.
            if prior := await tx.get_idempotency(scope, op, key):
                if prior.fingerprint != fp or prior.resource_id != rid:
                    raise _sh.ConflictError("Idempotency-Key was already used with a different request")
                return
            await tx.put_idempotency(
                rec.IdempotencyRecord(
                    scope=scope,
                    operation=op,
                    key=key,
                    fingerprint=fp,
                    resource_type=rtype,
                    resource_id=rid,
                    default_workload_name=default_name,
                    default_inference_version=default_inference_version,
                )
            )

    async def _wf_resolve_refs(
        self, rt: rec.EasyDeLRuntimeSpec, *, force: bool = False, for_launch: bool = False
    ) -> tuple[rec.EasyDeLRuntimeSpec, list[str]]:
        return await _wh.resolve_runtime_refs(
            rt,
            self._allowed_git_hosts(),
            getattr(self, "dns_resolver", None),
            getattr(self, "ref_resolver", None),
            force=force,
            for_launch=for_launch,
        )

    async def _wf_render_plan(
        self,
        plan: _wh.LaunchPlan,
        force_resolve: bool,
        action_label: str,
        render_err: str,
    ) -> tuple[dict[str, object], rec.EasyDeLRuntimeSpec, dict[str, tp.Any], str]:
        """Resolve external refs before opening the admission and receipt transaction."""
        hosts = self._allowed_git_hosts()
        norm_cfg, canon_yaml = _wh.validate_workflow_doc(plan.config, plan.rt, plan.hw, plan.env, plan.secrets, hosts)
        res_rt, warnings = await self._wf_resolve_refs(plan.rt, force=force_resolve, for_launch=True)
        _wh.require_resolved_easydel_commit(res_rt, warnings, action_label)
        inputs = _wh.build_pool_submit_kwargs(plan, norm_cfg, res_rt, hosts, render_err)
        return inputs, res_rt, norm_cfg, canon_yaml

    async def _wf_enrich_launches(
        self, tx: RepositorySession, wf: rec.WorkflowRecord, launches: Sequence[rec.WorkflowLaunchRecord]
    ) -> list[WorkflowLaunchEnrichment]:
        now = rec.utcnow()
        out: list[WorkflowLaunchEnrichment] = []
        for launch in launches:
            wl = await tx.get_workload(launch.workload_id)
            if wl is not None and (wl.org_id != wf.org_id or wl.project_id != wf.project_id):
                wl = None
            out.append(
                WorkflowLaunchEnrichment(launch, None, None, None, None)
                if wl is None
                else WorkflowLaunchEnrichment(
                    launch,
                    *_wh.compute_workload_telemetry(wl, await tx.list_leases(workload_id=wl.id), now=now),
                    workload_generation=wl.generation,
                )
            )
        return out

    async def validate_easydel_workflow(
        self,
        principal: rec.Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        elarge_config: Mapping[str, tp.Any] | None = None,
        elarge_yaml: str | None = None,
        runtime: Mapping[str, tp.Any] | None = None,
        hardware: Mapping[str, tp.Any] | None = None,
        environment: Mapping[str, str] | None = None,
        secret_mounts: Mapping[str, str] | None = None,
    ) -> dict[str, tp.Any]:
        raw = locals()
        self._require_scope_access(principal, org_id=org_id, project_id=project_id)
        policy: rec.PolicyRecord | None = None
        check_policy = bool(secret_mounts and org_id is not None and project_id is not None)
        if check_policy and org_id is not None and project_id is not None:
            async with _sh.read_view(self.repository) as tx:
                policy = await tx.get_policy(org_id, project_id)
        return _wh.validate_workflow_request(raw, policy, check_policy, self._allowed_git_hosts())

    async def render_easydel_workflow(
        self,
        principal: rec.Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        elarge_config: Mapping[str, tp.Any] | None = None,
        elarge_yaml: str | None = None,
        runtime: Mapping[str, tp.Any] | None = None,
        hardware: Mapping[str, tp.Any] | None = None,
        tracking: Mapping[str, tp.Any] | None = None,
        environment: Mapping[str, str] | None = None,
        secret_mounts: Mapping[str, str] | None = None,
        workflow_meta: Mapping[str, tp.Any] | None = None,
        resolve_refs: bool = False,
    ) -> dict[str, tp.Any]:
        raw = locals()
        self._require_scope_access(principal, org_id=org_id, project_id=project_id)
        source: Mapping[str, tp.Any] | str | None = elarge_yaml if elarge_yaml is not None else elarge_config
        if source is None:
            raise _sh.InputError("Provide either elarge_config or elarge_yaml")
        eff_rt: Mapping[str, tp.Any] | None = runtime
        ref_warnings: list[str] = []
        if resolve_refs:
            res_rt, ref_warnings = await self._wf_resolve_refs(
                _wh.coerce_wf_model(rec.EasyDeLRuntimeSpec, runtime, "workflow runtime"), for_launch=True
            )
            _wh.require_resolved_easydel_commit(res_rt, ref_warnings, "render workflow with resolve_refs=true")
            eff_rt = res_rt.model_dump(mode="json")
        return _wh.render_workflow_preview(source, raw, eff_rt, self._allowed_git_hosts(), ref_warnings)

    async def list_workflows(
        self,
        principal: rec.Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        scope: tp.Literal["all", "mine", "shared", "team"] = "all",
        mode: str | None = None,
        trainer_type: str | None = None,
        tag: str | None = None,
        owner: str | None = None,
        forked_from_id: str | None = None,
        include_archived: bool = False,
        q: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[WorkflowSummaryItem], int, str | None]:
        raw = locals()
        self._require_scope_access(principal, org_id=org_id, project_id=project_id)
        filters = _wh.normalize_list_filters(raw)
        offset = _wh.decode_list_cursor(cursor)
        async with _sh.read_view(self.repository) as tx:
            filtered = [
                wf
                for wf in await tx.list_workflows(
                    org_id=org_id, project_id=project_id, include_archived=include_archived
                )
                if _wh.can_view_workflow(self.authorizer, principal, wf)
                and _wh.matches_workflow_filters(wf, principal.subject, scope, filters)
            ]
            total = len(filtered)
            next_cursor = _wh.encode_list_cursor(offset + limit) if offset + limit < total else None
            summaries = [
                _wh.make_summary_item(
                    wf,
                    await tx.get_workflow_revision(wf.id, wf.latest_version),
                    await tx.get_workload(wf.last_workload_id) if wf.last_workload_id else None,
                    _wh.can_manage_workflow(self.authorizer, principal, wf),
                )
                for wf in filtered[offset : offset + limit]
            ]
            return summaries, total, next_cursor

    async def get_workflow_detail(
        self,
        principal: rec.Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        recent_launches_limit: int = 20,
    ) -> WorkflowDetailView:
        async with _sh.read_view(self.repository) as tx:
            wf = await self._wf_load_visible(tx, principal, workflow_id, org_id=org_id, project_id=project_id)
            latest_rev = await self._wf_require_rev(tx, wf.id, wf.latest_version)
            fork_parent = None
            if wf.forked_from_id is not None:
                p = await tx.get_workflow(wf.forked_from_id)
                fork_parent = _wh.project_fork_parent(
                    wf, p, bool(p and _wh.can_view_workflow(self.authorizer, principal, p))
                )
            forks = [
                _wh.project_fork_row(c)
                for c in await tx.list_workflows(include_archived=False)
                if c.forked_from_id == wf.id and _wh.can_view_workflow(self.authorizer, principal, c)
            ]
            recent = await self._wf_enrich_launches(
                tx, wf, await tx.list_workflow_launches(wf.id, limit=recent_launches_limit)
            )
        return WorkflowDetailView(
            wf, latest_rev, _wh.can_manage_workflow(self.authorizer, principal, wf), fork_parent, forks, recent
        )

    async def list_workflow_revisions(
        self, principal: rec.Principal, workflow_id: str, *, org_id: str | None = None, project_id: str | None = None
    ) -> tuple[rec.WorkflowRecord, list[rec.WorkflowRevisionRecord]]:
        async with _sh.read_view(self.repository) as tx:
            wf = await self._wf_load_visible(tx, principal, workflow_id, org_id=org_id, project_id=project_id)
            return wf, await tx.list_workflow_revisions(wf.id)

    async def get_workflow_revision(
        self,
        principal: rec.Principal,
        workflow_id: str,
        version: int,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
    ) -> tuple[rec.WorkflowRecord, rec.WorkflowRevisionRecord]:
        if version < 1:
            raise _sh.InputError("version must be >= 1")
        async with _sh.read_view(self.repository) as tx:
            wf = await self._wf_load_visible(tx, principal, workflow_id, org_id=org_id, project_id=project_id)
            return wf, await self._wf_require_rev(tx, wf.id, version)

    async def diff_workflow(
        self,
        principal: rec.Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        from_version: int | None = None,
        to_version: int | None = None,
        against: str | None = None,
    ) -> dict[str, tp.Any]:
        if against is not None and against != "fork_parent":
            raise _sh.InputError("against must be 'fork_parent'")
        async with _sh.read_view(self.repository) as tx:
            wf = await self._wf_load_visible(tx, principal, workflow_id, org_id=org_id, project_id=project_id)
            rver = to_version if to_version is not None else wf.latest_version
            rrev = await self._wf_require_rev(tx, wf.id, rver)
            if against == "fork_parent":
                if wf.forked_from_id is None or wf.forked_from_version is None:
                    raise _sh.InputError(f"workflow {wf.id!r} is not forked from another workflow")
                if (parent := await tx.get_workflow(wf.forked_from_id)) is None:
                    raise _sh.NotFoundError(f"fork parent workflow {wf.forked_from_id!r} not found")
                if not _wh.can_view_workflow(self.authorizer, principal, parent):
                    raise _sh.AuthorizationError("you do not have permission to view the fork parent workflow")
                lver = from_version if from_version is not None else wf.forked_from_version
                lrev = await self._wf_require_rev(tx, parent.id, lver, "fork parent ")
                llbl = f"{parent.name}@v{lver}"
                rlbl = f"{wf.name}@v{rver}"
            else:
                lver = from_version if from_version is not None else max(1, rver - 1)
                lrev = await self._wf_require_rev(tx, wf.id, lver)
                llbl = f"v{lver}"
                rlbl = f"v{rver}"
        return _wh.compute_workflow_diff(lrev, rrev, llbl, rlbl)

    async def list_workflow_launches(
        self,
        principal: rec.Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        limit: int = 50,
    ) -> tuple[rec.WorkflowRecord, list[WorkflowLaunchEnrichment]]:
        _wh.check_workflow_list_limit(limit)
        async with _sh.read_view(self.repository) as tx:
            wf = await self._wf_load_visible(tx, principal, workflow_id, org_id=org_id, project_id=project_id)
            return wf, await self._wf_enrich_launches(tx, wf, await tx.list_workflow_launches(wf.id, limit=limit))

    async def create_workflow(
        self,
        principal: rec.Principal,
        *,
        org_id: str,
        project_id: str,
        name: str,
        description: str = "",
        mode: rec.EasyDeLWorkflowMode | str | None = None,
        tags: Sequence[str] = (),
        visibility: rec.WorkflowVisibility | str = rec.WorkflowVisibility.PRIVATE,
        shared_with: Sequence[str] = (),
        elarge_config: Mapping[str, tp.Any] | None = None,
        elarge_yaml: str | None = None,
        runtime: rec.EasyDeLRuntimeSpec | Mapping[str, tp.Any] | None = None,
        hardware: rec.WorkflowHardwareTemplate | Mapping[str, tp.Any] | None = None,
        tracking: rec.WorkflowTrackingTemplate | Mapping[str, tp.Any] | None = None,
        environment: Mapping[str, str] | None = None,
        secret_mounts: Mapping[str, str] | None = None,
        labels: Mapping[str, str] | None = None,
        change_note: str = "",
    ) -> tuple[rec.WorkflowRecord, rec.WorkflowRevisionRecord]:
        raw = locals()
        self.authorizer.require(principal, rec.Permission.SUBMIT, org_id=org_id, project_id=project_id)
        wf, rev, secrets = await _wh.prepare_created_workflow(
            raw,
            principal.subject,
            self._allowed_git_hosts(),
            getattr(self, "dns_resolver", None),
            getattr(self, "ref_resolver", None),
        )
        async with self.repository.transaction() as tx:
            await self._require_registered_scope(tx, org_id, project_id)
            _wh.validate_secret_mounts_policy(secrets, await tx.get_policy(org_id, project_id))
            await self._wf_save_new(
                tx,
                principal.subject,
                wf,
                rev,
                "workflow.created",
                {"version": 1, "mode": wf.mode.value, "visibility": wf.visibility.value},
            )
        return wf, rev

    async def update_workflow(
        self,
        principal: rec.Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        expected_version: int | None = None,
        name: tp.Any = _UNSET,
        description: tp.Any = _UNSET,
        mode: tp.Any = _UNSET,
        tags: tp.Any = _UNSET,
        visibility: tp.Any = _UNSET,
        shared_with: tp.Any = _UNSET,
        archived: tp.Any = _UNSET,
        elarge_config: tp.Any = _UNSET,
        elarge_yaml: tp.Any = _UNSET,
        runtime: tp.Any = _UNSET,
        hardware: tp.Any = _UNSET,
        tracking: tp.Any = _UNSET,
        environment: tp.Any = _UNSET,
        secret_mounts: tp.Any = _UNSET,
        labels: tp.Any = _UNSET,
        change_note: str = "",
        re_resolve_refs: bool = False,
    ) -> tuple[rec.WorkflowRecord, rec.WorkflowRevisionRecord, bool]:
        raw_args = locals()
        async with _sh.read_view(self.repository) as tx:
            observed = await self._wf_load_visible(
                tx, principal, workflow_id, org_id=org_id, project_id=project_id, manage_verb="modify"
            )
            _sh.check_expected_cas(observed, "workflow", expected_version=expected_version, record_id=workflow_id)
            prev_rev = await self._wf_require_rev(tx, observed.id, observed.latest_version)
        candidate, derived = await _wh.prepare_revision_update(
            prev_rev,
            raw_args,
            self._allowed_git_hosts(),
            getattr(self, "dns_resolver", None),
            getattr(self, "ref_resolver", None),
        )
        async with self.repository.transaction() as tx:
            cur = await self._wf_load_visible(
                tx, principal, workflow_id, org_id=org_id, project_id=project_id, manage_verb="modify"
            )
            _sh.check_expected_cas(cur, "workflow", expected_version=expected_version, record_id=workflow_id)
            if candidate is not None:
                if cur.latest_version != observed.latest_version:
                    raise _sh.ConflictError(
                        f"workflow {workflow_id!r} was updated concurrently to version {cur.latest_version}; retry"
                    )
                _wh.validate_secret_mounts_policy(
                    candidate["secret_mounts"], await tx.get_policy(cur.org_id, cur.project_id)
                )
            updated_wf, new_rev, updates = _wh.apply_workflow_update_records(
                cur, prev_rev, raw_args, principal.subject, rec.utcnow(), candidate, derived
            )
            await tx.put_workflow(updated_wf)
            payload: dict[str, tp.Any]
            if new_rev is not None:
                await tx.put_workflow_revision(new_rev)
                action = "workflow.revision_created"
                payload = {"version": new_rev.version, "re_resolved_refs": bool(re_resolve_refs)}
                rev_out = new_rev
                created = True
            else:
                action = "workflow.updated"
                payload = {"fields": sorted(k for k in updates if k != "updated_at")}
                rev_out = await self._wf_require_rev(tx, cur.id, cur.latest_version)
                created = False
            await tx.append_event(_wh.workflow_event(principal.subject, updated_wf, action, payload))
            return updated_wf, rev_out, created

    async def delete_workflow(
        self,
        principal: rec.Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        hard: bool = False,
    ) -> tuple[str, bool, bool]:
        async with self.repository.transaction() as tx:
            wf = await self._wf_load_visible(
                tx, principal, workflow_id, org_id=org_id, project_id=project_id, manage_verb="delete"
            )
            if hard:
                if wf.launch_count > 0 or await tx.list_workflow_launches(wf.id, limit=1):
                    raise _sh.ConflictError(
                        f"workflow {workflow_id!r} has launch history and cannot be hard-deleted; archive it instead"
                    )
                await tx.delete_workflow(wf.id)
                await tx.append_event(_wh.workflow_event(principal.subject, wf, "workflow.deleted", {"hard": True}))
                return wf.id, False, True
            if not wf.archived:
                archived_wf = wf.model_copy(update={"archived": True, "updated_at": rec.utcnow()})
                await tx.put_workflow(archived_wf)
                await tx.append_event(
                    _wh.workflow_event(principal.subject, archived_wf, "workflow.archived", {"hard": False})
                )
            return wf.id, True, False

    async def fork_workflow(
        self,
        principal: rec.Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        target_org_id: str | None = None,
        target_project_id: str | None = None,
        source_version: int | None = None,
        name: str | None = None,
        description: str | None = None,
        visibility: rec.WorkflowVisibility | str | None = None,
        preserve_allowed_secret_mounts: bool = False,
    ) -> tuple[rec.WorkflowRecord, rec.WorkflowRevisionRecord]:
        raw = locals()
        if source_version is not None and source_version < 1:
            raise _sh.InputError("source_version must be >= 1")
        async with self.repository.transaction() as tx:
            src = await self._wf_load_visible(tx, principal, workflow_id, org_id=org_id, project_id=project_id)
            dst_org = target_org_id or src.org_id
            dst_project = target_project_id or src.project_id
            self.authorizer.require(principal, rec.Permission.SUBMIT, org_id=dst_org, project_id=dst_project)
            await self._require_registered_scope(tx, dst_org, dst_project)
            ver = source_version if source_version is not None else src.latest_version
            src_rev = await self._wf_require_rev(tx, src.id, ver)
            kept = (
                _wh.filter_allowed_secret_mounts(src_rev.secret_mounts, await tx.get_policy(dst_org, dst_project))
                if preserve_allowed_secret_mounts
                else {}
            )
            now = rec.utcnow()
            forked_wf, forked_rev = _wh.build_fork_pair(
                src, src_rev, raw, principal.subject, dst_org, dst_project, ver, kept, now
            )
            await tx.put_workflow(src.model_copy(update={"fork_count": src.fork_count + 1, "updated_at": now}))
            await self._wf_save_new(
                tx,
                principal.subject,
                forked_wf,
                forked_rev,
                "workflow.forked",
                {"forked_from_id": src.id, "forked_from_version": ver, "preserved_secret_mounts": sorted(kept)},
            )
            return forked_wf, forked_rev

    async def launch_workflow(
        self,
        principal: rec.Principal,
        workflow_id: str,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        version: int | None = None,
        name: str | None = None,
        fleet: str | None = None,
        require_latest: bool = False,
        shape: str | None = None,
        pods: int | None = None,
        zone: str | None = None,
        tpu_chips: rec.TpuChipRequest | Mapping[str, tp.Any] | None = None,
        priority_band: rec.PriorityBand | str | None = None,
        estimated_duration_seconds: int | None = None,
        experiment_id: str | None = None,
        config_overrides: Mapping[str, tp.Any] | None = None,
        hook_inputs_overrides: Mapping[str, Mapping[str, tp.Any]] | None = None,
        ref_override: str | None = None,
        secret_mounts_override: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[rec.WorkflowLaunchRecord, rec.WorkloadRecord, bool]:
        if version is not None and version < 1:
            raise _sh.InputError("version must be >= 1")
        ov = locals()
        explicit_key = _sh._validate_idempotency_key(idempotency_key) if idempotency_key is not None else None
        async with _sh.read_view(self.repository) as tx:
            wf = await self._wf_load_visible(tx, principal, workflow_id, org_id=org_id, project_id=project_id)
            self.authorizer.require(principal, rec.Permission.SUBMIT, org_id=wf.org_id, project_id=wf.project_id)
            if wf.archived:
                raise _sh.ConflictError(f"workflow {wf.id!r} is archived; unarchive it before launching")
            rev = await self._wf_require_rev(tx, wf.id, version if version is not None else wf.latest_version)
            scope = _sh._scope(wf.org_id, wf.project_id)
            # An omitted display name was derived from the workflow at admission.
            # Reuse the original default even after a metadata-only rename.
            if explicit_key and not _wh._clean_opt(name):
                receipt = await tx.get_idempotency(scope, "workflow.launch", explicit_key)
                if receipt and receipt.default_workload_name is not None:
                    ov = {**ov, "name": receipt.default_workload_name}
            plan = _wh.prepare_launch_plan(wf, rev, principal.subject, scope, explicit_key, ov)
            if (prior := await self._wf_check_idem(tx, scope, "workflow.launch", explicit_key, plan.fp)) is not None:
                prior_wl = await tx.get_workload(prior.resource_id)
                prior_launch = await tx.get_workflow_launch_by_workload(prior.resource_id)
                if prior_wl is not None and prior_launch is not None:
                    return prior_launch, prior_wl, True
                raise _sh.ConflictError("Original workflow receipt is unavailable")
            if require_latest and rev.version != wf.latest_version:
                raise _sh.ConflictError("Workflow revision changed; preview again")

        inputs, res_rt, _, _ = await self._wf_render_plan(
            plan, ref_override is not None, "launch workflow", "EasyDeL workflow launch"
        )
        async with self.repository.transaction() as tx:
            wl, replayed = await self.submit_pool_workload(
                principal, tx=tx, expected_workflow=(wf.id, rev.version) if require_latest else None, **inputs
            )
            if (existing := await tx.get_workflow_launch_by_workload(wl.id)) is not None:
                return existing, wl, True
            now = rec.utcnow()
            launch = _wh.build_launch_record(plan, wf.id, rev.version, wl.id, res_rt.resolved_commit, now)
            await tx.put_workflow_launch(launch)
            event_wf = wf
            if (cur := await tx.get_workflow(wf.id)) is not None:
                event_wf = cur.model_copy(
                    update={
                        "launch_count": cur.launch_count + 1,
                        "last_launched_at": now,
                        "last_workload_id": wl.id,
                        "updated_at": now,
                    }
                )
                await tx.put_workflow(event_wf)
            await self._wf_put_idem(
                tx,
                scope,
                "workflow.launch",
                explicit_key,
                plan.fp,
                "workflow_launch",
                wl.id,
                default_name=plan.name if not _wh._clean_opt(name) else None,
            )
            await tx.append_event(_wh.workflow_launched_event(principal.subject, event_wf, launch, rev.version))
        return launch, wl, replayed

    async def kickoff_evaluation(
        self,
        principal: rec.Principal,
        *,
        org_id: str | None = None,
        project_id: str | None = None,
        name: str | None = None,
        inference_workflow_id: str | None = None,
        inference_version: int | None = None,
        training_output: rec.TrainingOutputApproval | Mapping[str, object] | None = None,
        require_latest: bool = False,
        require_approved_endpoint: bool = False,
        validate_admission: Callable[[], None] | None = None,
        live_endpoint: Mapping[str, tp.Any] | None = None,
        benchmarks: Sequence[str],
        eval_options: Mapping[str, tp.Any] | None = None,
        fleet: str | None = None,
        shape: str | None = None,
        pods: int | None = None,
        zone: str | None = None,
        tpu_chips: rec.TpuChipRequest | Mapping[str, tp.Any] | None = None,
        priority_band: rec.PriorityBand | str | None = None,
        estimated_duration_seconds: int | None = None,
        runtime: rec.EasyDeLRuntimeSpec | Mapping[str, tp.Any] | None = None,
        experiment_id: str | None = None,
        run_group: str | None = None,
        run_tags: Sequence[str] | None = None,
        save_as_workflow: bool = False,
        visibility: rec.WorkflowVisibility | str = rec.WorkflowVisibility.PRIVATE,
        secret_mounts_override: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[
        rec.WorkloadRecord,
        rec.WorkflowRecord | None,
        rec.WorkflowLaunchRecord | None,
        dict[str, tp.Any],
        list[str],
        bool,
    ]:
        prepared = await self._prepare_evaluation(
            principal, locals(), require_latest=require_latest, key=idempotency_key
        )
        plan = prepared.launch
        explicit_key = prepared.transport_key
        target_org, target_project = plan.org_id, plan.project_id
        scope = _sh._scope(target_org, target_project)
        if explicit_key:
            async with _sh.read_view(self.repository) as tx:
                prior = await self._wf_check_idem(tx, scope, "evaluation.kickoff", explicit_key, plan.fp)
                if prior is not None:
                    prior_wl = await tx.get_workload(prior.resource_id)
                    if prior_wl is None or prior_wl.created_by != principal.subject:
                        raise _sh.ConflictError("Original evaluation receipt is unavailable")
                    sw_id = prior_wl.spec.metadata.get("eyvan.workflow_id")
                    return (
                        prior_wl,
                        await tx.get_workflow(sw_id) if sw_id else None,
                        await tx.get_workflow_launch_by_workload(prior_wl.id) if sw_id else None,
                        copy.deepcopy(plan.config),
                        list(plan.benchmarks),
                        True,
                    )
        if prepared.replay_only:
            raise _sh.ConflictError("Original evaluation receipt is unavailable")
        if validate_admission is not None:
            validate_admission()
        # A legacy unpinned request may recover its existing receipt above,
        # but a new reviewed submission must name the exact previewed revision.
        if require_latest and prepared.revision is not None and inference_version is None:
            raise _sh.InputError("Pass the inference_version returned by preview_evaluation")
        handoff = await self._validate_evaluation_dependencies(
            prepared, preview=False, require_approved_endpoint=require_approved_endpoint
        )
        if handoff is not None:
            require_latest = True
        return await self._launch_evaluation(
            principal,
            prepared,
            handoff,
            require_latest=require_latest,
            default_name=not _wh._clean_opt(name),
            default_version=inference_version is None,
        )

    async def _prepare_evaluation(
        self,
        principal: rec.Principal,
        ov: Mapping[str, tp.Any],
        *,
        require_latest: bool,
        key: str | None = None,
        preview: bool = False,
    ) -> EvaluationPlan:
        """Resolve one visible source and the same effective launch inputs for preview and submission."""
        org_id, project_id = ov.get("org_id"), ov.get("project_id")
        inference_workflow_id = ov.get("inference_workflow_id")
        inference_version = ov.get("inference_version")
        live_endpoint = ov.get("live_endpoint")
        training_output = ov.get("training_output")
        has_inf = bool(inference_workflow_id and inference_workflow_id.strip())
        has_live = live_endpoint is not None
        if has_inf == has_live:
            raise _sh.InputError("Provide exactly one of 'inference_workflow_id' or 'live_endpoint'")
        if inference_version is not None and (not has_inf or inference_version < 1):
            raise _sh.InputError(
                "'inference_version' requires 'inference_workflow_id'"
                if not has_inf
                else "inference_version must be >= 1"
            )
        explicit_key = _sh._validate_idempotency_key(key) if key is not None else None
        src_wf: rec.WorkflowRecord | None = None
        src_rev: rec.WorkflowRevisionRecord | None = None
        replay_only = False
        handoff = None
        if training_output is not None:
            if not self.training_handoff_enabled:
                raise _sh.UnavailableError("Verified training output handoff is not enabled on this plane")
            if not has_inf or inference_version is None or (not preview and not explicit_key):
                raise _sh.InputError("Training evaluation requires a pinned inference workflow and Idempotency-Key")
            if ov["save_as_workflow"] or ov.get("runtime") is not None or ov.get("secret_mounts_override") is not None:
                raise _sh.InputError("Training evaluation uses the reviewed runtime and cannot create a workflow")
            # Only the sealed revision and benchmark list are reviewed. Even a
            # seemingly equivalent override must not silently change the grant.
            overrides = (
                "name",
                "eval_options",
                "fleet",
                "shape",
                "pods",
                "zone",
                "tpu_chips",
                "priority_band",
                "estimated_duration_seconds",
                "experiment_id",
                "run_group",
                "run_tags",
            )
            if any(ov.get(k) is not None for k in overrides) or ov["visibility"] != rec.WorkflowVisibility.PRIVATE:
                raise _sh.ConflictError("Training evaluation requires private defaults and no overrides")
            require_latest = True
        async with _sh.read_view(self.repository) as tx:
            if has_inf:
                assert inference_workflow_id is not None
                src_wf = await self._wf_load_visible(
                    tx,
                    principal,
                    inference_workflow_id.strip(),
                    org_id=org_id if require_latest else None,
                    project_id=project_id if require_latest else None,
                )
                target_org = org_id or src_wf.org_id
                target_project = project_id or src_wf.project_id
            else:
                if not org_id or not project_id:
                    raise _sh.InputError("org_id and project_id are required when attaching to a live_endpoint")
                target_org = org_id
                target_project = project_id
            self.authorizer.require(principal, rec.Permission.SUBMIT, org_id=target_org, project_id=target_project)
            await self._require_registered_scope(tx, target_org, target_project)
            scope = _sh._scope(target_org, target_project)
            if src_wf is not None:
                version = inference_version or src_wf.latest_version
                if require_latest and (src_wf.org_id, src_wf.project_id) != (target_org, target_project):
                    raise _sh.NotFoundError("Inference workflow not found in this project")
                # Validate the full fingerprint (including the subject) after applying defaults.
                if explicit_key and (receipt := await tx.get_idempotency(scope, "evaluation.kickoff", explicit_key)):
                    # Never submit with recovered defaults if the receipt expires between reads.
                    replay_only = True
                    original = await tx.get_workload(receipt.resource_id)
                    if original is None or original.created_by != principal.subject:
                        raise _sh.ConflictError("Original evaluation receipt is unavailable")
                    if original.spec.metadata.get("eyvan.inference_workflow_id") != src_wf.id:
                        raise _sh.ConflictError("Idempotency-Key was already used with a different request")
                    if not _wh._clean_opt(ov.get("name")):
                        if receipt.default_workload_name is not None:
                            ov = {**ov, "name": receipt.default_workload_name}
                        elif _wh.legacy_evaluation_default(src_wf, original, ov["benchmarks"]):
                            ov = {**ov, "name": original.spec.name}
                    if inference_version is None:
                        if receipt.default_inference_version is not None:
                            version = receipt.default_inference_version
                        elif (
                            receipt.default_workload_name is None
                            and receipt.resource_type == "evaluation_kickoff"
                            and original.spec.metadata.get("eyvan.eval_kickoff") == "true"
                            and "eyvan.inference_version_pinned" not in original.spec.metadata
                        ):
                            # Before defaults were recorded, even a custom-named evaluation
                            # could select latest. The full effective fingerprint must still match.
                            stored = original.spec.metadata.get("eyvan.inference_workflow_version", "")
                            if stored.isdecimal() and len(stored) <= 18 and 0 < int(stored) < version:
                                version = int(stored)
                elif src_wf.archived:
                    raise _sh.ConflictError(
                        f"workflow {src_wf.id!r} is archived; unarchive it before launching evaluations"
                    )
                elif require_latest and version != src_wf.latest_version:
                    raise _sh.ConflictError("Inference workflow revision changed")
                src_rev = await self._wf_require_rev(tx, src_wf.id, version)
            plan = _wh.assemble_eval_kickoff_plan(
                ov, principal.subject, target_org, target_project, scope, src_wf, src_rev, explicit_key
            )
            if require_latest and src_rev is not None:
                source_config = src_rev.elarge_config
                if not any(
                    _wh.infer_workflow_mode(doc) is rec.EasyDeLWorkflowMode.SERVE
                    for doc in (source_config, _wh.unwrap_elarge_config(source_config))
                ):
                    raise _sh.InputError("Select a saved serving revision, not another evaluation or model recipe")
            if training_output is not None:
                plan, handoff = await prepare_handoff(
                    tx,
                    self.authorizer,
                    principal,
                    plan,
                    rec.TrainingOutputApproval.model_validate(training_output),
                    explicit_key or "",
                )
        return EvaluationPlan(plan, src_wf, src_rev, handoff, explicit_key, replay_only)

    async def _validate_evaluation_dependencies(
        self, prepared: EvaluationPlan, *, preview: bool, require_approved_endpoint: bool
    ) -> TrainingHandoff | None:
        """Check execution policy only for previews and fresh admissions, not receipt reads."""
        handoff, plan = prepared.handoff, prepared.launch
        if require_approved_endpoint and plan.live_openai:
            ref = plan.secrets.get("EVAL_API_KEY")
            for url in (plan.live_openai, plan.live_anthropic):
                if url and (
                    not ref or (plan.org_id, plan.project_id, url, ref) not in self.approved_evaluation_endpoints
                ):
                    raise _sh.AuthorizationError("Endpoint and secret reference not approved for this project")
        if plan.secrets:
            async with _sh.read_view(self.repository) as tx:
                _wh.validate_secret_mounts_policy(plan.secrets, await tx.get_policy(plan.org_id, plan.project_id))
        if handoff is None:
            return None
        payload = await self.read_managed_artifact(
            org_id=plan.org_id, project_id=plan.project_id, uri=handoff.manifest_uri, preview=preview
        )
        return handoff.verify_manifest(payload, plan)

    async def _launch_evaluation(
        self,
        principal: rec.Principal,
        prepared: EvaluationPlan,
        handoff: TrainingHandoff | None,
        *,
        require_latest: bool,
        default_name: bool,
        default_version: bool,
    ) -> tuple[
        rec.WorkloadRecord,
        rec.WorkflowRecord | None,
        rec.WorkflowLaunchRecord | None,
        dict[str, tp.Any],
        list[str],
        bool,
    ]:
        plan, src_wf, src_rev = prepared.launch, prepared.workflow, prepared.revision
        target_org, target_project = plan.org_id, plan.project_id
        scope = _sh._scope(target_org, target_project)
        # With both inputs explicit neither frozen default is present. Distinguish
        # these admissions from legacy unpinned receipts without changing their fingerprint.
        if src_rev and not default_version and not default_name and prepared.transport_key:
            plan.wl_meta["eyvan.inference_version_pinned"] = "true"
        inputs, res_rt, norm_cfg, canon_yaml = await self._wf_render_plan(
            plan, False, "kick off evaluation", "EasyDeL evaluation kickoff"
        )
        saved_wf: rec.WorkflowRecord | None = None
        saved_launch: rec.WorkflowLaunchRecord | None = None
        async with self.repository.transaction() as tx:
            wl, replayed = await self.submit_pool_workload(
                principal,
                tx=tx,
                expected_workflow=(src_wf.id, src_rev.version) if require_latest and src_wf and src_rev else None,
                handoff=handoff,
                **inputs,
            )
            if handoff is not None:
                # The handoff writes both replay keys, the artifact reference and launch event.
                return wl, None, None, norm_cfg, list(plan.benchmarks), replayed
            now = rec.utcnow()
            if plan.saved_wf_id and plan.launch_id:
                ex_wf = await tx.get_workflow(plan.saved_wf_id)
                ex_launch = await tx.get_workflow_launch_by_workload(wl.id)
                if ex_wf is not None and ex_launch is not None:
                    saved_wf = ex_wf
                    saved_launch = ex_launch
                    replayed = True
                else:
                    saved_wf, saved_rev, saved_launch = _wh.build_saved_eval_records(
                        plan, wl.id, src_wf, norm_cfg, canon_yaml, res_rt, now
                    )
                    await self._wf_save_new(
                        tx,
                        principal.subject,
                        saved_wf,
                        saved_rev,
                        "workflow.created",
                        {"version": 1, "mode": saved_wf.mode.value, "benchmarks": list(plan.benchmarks)},
                    )
                    await tx.put_workflow_launch(saved_launch)
                    await tx.append_event(_wh.workflow_launched_event(principal.subject, saved_wf, saved_launch, 1))
            await self._wf_put_idem(
                tx,
                scope,
                "evaluation.kickoff",
                prepared.transport_key,
                plan.fp,
                "evaluation_kickoff",
                wl.id,
                default_name=plan.name if src_rev and default_name else None,
                default_inference_version=src_rev.version if src_rev and default_version else None,
            )
            if not replayed:
                await tx.append_event(
                    _sh.build_audit_event(
                        actor=principal.subject,
                        org_id=target_org,
                        project_id=target_project,
                        entity_type="workload",
                        entity_id=wl.id,
                        action="evaluation.launched",
                        payload={
                            "workload_id": wl.id,
                            "workflow_id": saved_wf.id if saved_wf else None,
                            "inference_workflow_id": src_wf.id if src_wf else None,
                            "live_endpoint": plan.live_openai is not None,
                            "benchmarks": list(plan.benchmarks),
                            "fleet": plan.hw.fleet,
                            "shape": plan.hw.shape,
                            "pods": plan.hw.pods,
                        },
                    )
                )
        return wl, saved_wf, saved_launch, norm_cfg, list(plan.benchmarks), replayed


__all__ = ("WorkflowDetailView", "WorkflowsMixin")
