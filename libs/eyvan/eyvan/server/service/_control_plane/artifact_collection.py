# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s

_DELETE_INCONCLUSIVE_ERRORS = (
    s.art.ManagedArtifactDeleteInconclusiveError,
    s.art.ManagedArtifactOperationInconclusiveError,
    s.art.InvalidManagedArtifactURI,
    OSError,
)


def _within_retention_or_held(rec, moment: s.datetime, grace_period_s: float, windows: dict[str, float | None]) -> bool:
    if rec.hold is not None and rec.hold.active_at(moment):
        return True
    if (window := windows.get(rec.kind, grace_period_s)) is None:
        return True
    latest = max(rec.activated_at or rec.created_at, rec.upload_started_at or rec.created_at)
    return latest > moment - s.timedelta(seconds=window)


class ArtifactCollectionMixin:
    """Transactional artifact supersession marking and garbage collection operations."""

    async def mark_superseded_results_once(self, *, now: s.datetime | None = None) -> int:
        moment = now or s.utcnow()
        marked = 0
        async with self.repository.transaction() as tx:
            for wl in await tx.list_workloads():
                ex = wl.spec.execution
                if (
                    not isinstance(ex, s.rec.CallableExecution)
                    or not ex.result_uri
                    or not s.art.is_managed_uri(ex.result_uri)
                ):
                    continue
                current = ex.result_uri
                for ref in await tx.list_artifact_references(
                    org_id=wl.org_id, project_id=wl.project_id, workload_id=wl.id
                ):
                    if ref.uri == current or not ref.uri.startswith(s._MANAGED_RESULT_PREFIX):
                        continue
                    rec = await tx.get_managed_artifact(wl.org_id, wl.project_id, ref.uri)
                    if rec is None or rec.superseded_at is not None:
                        continue
                    upd = {"superseded_at": moment, "superseded_by_uri": current, "updated_at": moment}
                    await tx.put_managed_artifact(rec.model_copy(update=upd))
                    marked += 1
        return marked

    async def collectable_artifacts(
        self, principal: s.Principal, *, org_id: str, project_id: str, now: s.datetime | None = None
    ) -> list[s.ManagedArtifactRecord]:
        self._auth(principal, s.Permission.READ, org_id, project_id)
        moment = now or s.utcnow()
        collectable = []
        async with self.repository.transaction() as tx:
            for rec in await tx.list_managed_artifacts(org_id=org_id, project_id=project_id, limit=100_000):
                live = await tx.list_artifact_references(
                    org_id=org_id, project_id=project_id, uri=rec.uri, active_only=True
                )
                if rec.collectable_at(moment, has_live_reference=bool(live)):
                    collectable.append(rec)
        return collectable

    async def _execute_artifact_deletion_claim(
        self, claim, *, principal: s.Principal, now: s.datetime
    ) -> tuple[bool, bool]:
        if self.artifact_store is None or claim.object_version is None:
            return False, False
        try:
            result = await s.asyncio.to_thread(
                self.artifact_store.delete_versioned,
                claim.uri,
                org_id=claim.org_id,
                project_id=claim.project_id,
                object_version=claim.object_version,
            )
        except _DELETE_INCONCLUSIVE_ERRORS:
            return False, False
        if result.status is s.art.ManagedArtifactDeleteStatus.VERSION_MISMATCH:
            reason = "conditional deletion observed a different physical version"
            await self._quarantine_record(claim, reason, principal.subject, result.current_metadata)
            return False, False
        async with self.repository.transaction() as tx:
            cur = await tx.get_managed_artifact(claim.org_id, claim.project_id, claim.uri)
            if (
                cur is None
                or cur.state is not s.ManagedArtifactState.DELETING
                or (cur.record_generation, cur.deletion_claim_id, cur.object_version)
                != (claim.record_generation, claim.deletion_claim_id, claim.object_version)
            ):
                return False, False
            upd = self._deleted_artifact_update(now, clear_claim=True)
            ev = {
                "kind": cur.kind,
                "size_bytes": cur.size_bytes,
                "record_generation": cur.record_generation,
                "object_version": cur.object_version,
                "provider_status": result.status.value,
            }
            await self._transition_artifact(tx, principal, cur, "artifact.collected", upd, ev)
        return True, result.status is s.art.ManagedArtifactDeleteStatus.DELETED

    async def collect_artifacts_once(
        self,
        *,
        org_id: str,
        project_id: str,
        principal: s.Principal | None = None,
        grace_period_s: float = s.DEFAULT_ARTIFACT_GRACE_PERIOD_S,
        retention_by_kind: s.tp.Mapping[str, float | None] | None = None,
        dry_run: bool = True,
        limit: int = 500,
        now: s.datetime | None = None,
    ) -> s.ArtifactCollection:
        self._require_artifact_store()
        self._require_limit(limit, 10_000, "collection")
        if not s._is_finite_nonnegative_number(grace_period_s):
            raise s.InputError("artifact collection grace period must be finite and non-negative")
        moment = now or s.utcnow()
        actor = principal or s.Principal(subject="system:artifact-collector")
        if principal is not None:
            self._auth(principal, s.Permission.MANAGE_PROJECT, org_id, project_id)
        windows: dict[str, float | None] = dict(retention_by_kind or {})
        if any(v is not None and not s._is_finite_nonnegative_number(v) for v in windows.values()):
            raise s.InputError("artifact retention windows must be finite non-negative numbers or null")
        collected: list[str] = []
        reclaimed = 0
        scan_limit = 10_000
        async with self.repository.transaction() as tx:
            deleting = await tx.list_managed_artifacts_by_state(
                state=s.ManagedArtifactState.DELETING, org_id=org_id, project_id=project_id, limit=scan_limit + 1
            )
            active = await tx.list_collectable_managed_artifacts(
                org_id=org_id,
                project_id=project_id,
                now=moment,
                grace_period_s=grace_period_s,
                retention_by_kind=windows,
                limit=scan_limit + 1,
            )
        capped = len(deleting) > scan_limit or len(active) > scan_limit
        deleting = deleting[:scan_limit]
        active = active[:scan_limit]

        async def _collect(claim: s.ManagedArtifactRecord) -> None:
            nonlocal reclaimed
            if dry_run:
                collected.append(claim.uri)
                reclaimed += claim.size_bytes
                return
            finalized, removed = await self._execute_artifact_deletion_claim(claim, principal=actor, now=moment)
            if finalized:
                collected.append(claim.uri)
                reclaimed += claim.size_bytes if removed else 0

        for cand in deleting:
            if len(collected) >= limit:
                capped = True
                break
            await _collect(cand)

        for cand in active:
            if len(collected) >= limit:
                capped = True
                break
            if _within_retention_or_held(cand, moment, grace_period_s, windows):
                continue
            claim = None
            async with self.repository.transaction() as tx:
                cur = await tx.get_managed_artifact(org_id, project_id, cand.uri)
                if (
                    cur is None
                    or cur.state is not s.ManagedArtifactState.ACTIVE
                    or _within_retention_or_held(cur, moment, grace_period_s, windows)
                    or await tx.list_artifact_references(
                        org_id=org_id, project_id=project_id, uri=cur.uri, active_only=True
                    )
                ):
                    continue
                if dry_run:
                    claim = cur
                elif cur.object_version is None:
                    s.logger.error("active artifact %s has no provider version", cur.uri)
                else:
                    claim_id = s._new_id("artifact_delete")
                    next_gen = cur.record_generation + 1
                    upd = {
                        "state": s.ManagedArtifactState.DELETING,
                        "record_generation": next_gen,
                        "updated_at": moment,
                        "deletion_claim_id": claim_id,
                        "deletion_started_at": moment,
                        "quarantine_reason": None,
                    }
                    ev = {"record_generation": next_gen, "object_version": cur.object_version, "claim_id": claim_id}
                    claim = await self._transition_artifact(tx, actor, cur, "artifact.deletion_claimed", upd, ev)
            if claim is not None:
                await _collect(claim)

        async with self.repository.transaction() as tx:
            held, referenced, within_grace = await tx.count_managed_artifact_protections(
                org_id=org_id,
                project_id=project_id,
                now=moment,
                grace_period_s=grace_period_s,
                retention_by_kind=windows,
            )
        return s.ArtifactCollection(
            collected_uris=tuple(collected),
            reclaimed_bytes=reclaimed,
            held=held,
            referenced=referenced,
            within_grace=within_grace,
            capped=capped,
            dry_run=dry_run,
        )

    async def artifact_references(
        self, principal: s.Principal, *, org_id: str, project_id: str, uri: str, active_only: bool = False
    ) -> list[s.rec.ArtifactReferenceRecord]:
        self._auth(principal, s.Permission.READ, org_id, project_id)
        async with self.repository.transaction() as tx:
            await self._require_indexed_artifact(tx, org_id, project_id, uri)
            return await tx.list_artifact_references(
                org_id=org_id, project_id=project_id, uri=uri, active_only=active_only
            )
