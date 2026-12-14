# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s

_RECOVERY_ACTOR = "system:artifact-recovery"
_INCONCLUSIVE_RECOVERY_ERRORS = (
    s.art.ManagedArtifactOperationInconclusiveError,
    s.art.ManagedArtifactInventoryError,
    s.art.ManagedArtifactVersionMismatchError,
    s.art.InvalidManagedArtifactURI,
    OSError,
)
_RECOVERY_STATES = (
    s.ManagedArtifactState.PENDING_UPLOAD,
    s.ManagedArtifactState.DELETING,
    s.ManagedArtifactState.DELETED,
)


class ArtifactRecoveryMixin:
    """Transactional artifact recovery and quota-lookup operations."""

    async def reconcile_artifact_lifecycle_once(
        self,
        *,
        org_id: str,
        project_id: str,
        now: s.datetime | None = None,
        recovery_grace_s: float = s.DEFAULT_ARTIFACT_RECOVERY_GRACE_S,
        limit: int = 100,
    ) -> dict[str, int]:
        store = self._require_artifact_store()
        if not s._is_finite_nonnegative_number(recovery_grace_s):
            raise s.InputError("artifact recovery grace period must be finite and non-negative")
        self._require_limit(limit, 1000, "recovery")
        moment = now or s.utcnow()
        cutoff = moment - s.timedelta(seconds=recovery_grace_s)
        counts = {"activated": 0, "released": 0, "deleted": 0, "quarantined": 0, "inconclusive": 0, "capped": 0}
        async with self.repository.transaction() as tx:
            batches = {
                st: await tx.list_managed_artifacts_by_state(
                    state=st, org_id=org_id, project_id=project_id, updated_before=cutoff, limit=limit + 1
                )
                for st in _RECOVERY_STATES
            }
        counts["capped"] = int(any(len(items) > limit for items in batches.values()))

        async def _quarantine(rec, reason: str, meta=None) -> None:
            counts["quarantined"] += int(await self._quarantine_record(rec, reason, _RECOVERY_ACTOR, meta) is not None)

        for rec in batches[s.ManagedArtifactState.PENDING_UPLOAD][:limit]:
            try:
                obs = await s.asyncio.to_thread(store.get_versioned, rec.uri, org_id=org_id, project_id=project_id)
            except FileNotFoundError:
                async with self.repository.transaction() as tx:
                    cur = await tx.get_managed_artifact(org_id, project_id, rec.uri)
                    if (
                        cur is None
                        or cur.state is not s.ManagedArtifactState.PENDING_UPLOAD
                        or cur.record_generation != rec.record_generation
                        or cur.updated_at > cutoff
                    ):
                        continue
                    upd = self._deleted_artifact_update(moment)
                    ev = {"record_generation": cur.record_generation}
                    await self._transition_artifact(
                        tx, _RECOVERY_ACTOR, cur, "artifact.upload_reservation_released", upd, ev
                    )
                    counts["released"] += 1
                continue
            except _INCONCLUSIVE_RECOVERY_ERRORS:
                counts["inconclusive"] += 1
                continue
            except (s.art.ManagedArtifactConflictError, ValueError) as exc:
                await _quarantine(
                    rec, "pending physical object could not be verified", getattr(exc, "current_metadata", None)
                )
                continue
            if obs.metadata.size_bytes != rec.size_bytes or s.hashlib.sha256(obs.payload).hexdigest() != rec.sha256:
                await _quarantine(rec, "pending physical object does not match its reservation", obs.metadata)
                continue
            try:
                await self.activate_managed_artifact_upload(
                    org_id=org_id,
                    project_id=project_id,
                    uri=rec.uri,
                    record_generation=rec.record_generation,
                    metadata=obs.metadata,
                    actor=_RECOVERY_ACTOR,
                )
            except s.ConflictError:
                continue
            counts["activated"] += 1

        recovery_principal = s.Principal(subject=_RECOVERY_ACTOR)
        for claim in batches[s.ManagedArtifactState.DELETING][:limit]:
            finalized, _ = await self._execute_artifact_deletion_claim(claim, principal=recovery_principal, now=moment)
            counts["deleted" if finalized else "inconclusive"] += 1

        for tomb in batches[s.ManagedArtifactState.DELETED][:limit]:
            try:
                obs = await s.asyncio.to_thread(store.get_versioned, tomb.uri, org_id=org_id, project_id=project_id)
            except FileNotFoundError:
                async with self.repository.transaction() as tx:
                    cur = await tx.get_managed_artifact(org_id, project_id, tomb.uri)
                    if (
                        cur is not None
                        and cur.state is s.ManagedArtifactState.DELETED
                        and cur.record_generation == tomb.record_generation
                    ):
                        await tx.put_managed_artifact(cur.model_copy(update={"updated_at": moment}))
                continue
            except s.art.ManagedArtifactConflictError as exc:
                msg = "physical object appeared after lifecycle deletion with invalid bytes"
                await _quarantine(tomb, msg, exc.current_metadata)
                continue
            except (*_INCONCLUSIVE_RECOVERY_ERRORS, ValueError):
                counts["inconclusive"] += 1
                continue
            await _quarantine(tomb, "physical object appeared after lifecycle deletion", obs.metadata)
        return counts

    @staticmethod
    async def _artifact_quota(tx, *, org_id: str, project_id: str) -> int | None:
        for scope_project in (project_id, None):
            if (q := await tx.get_quota(org_id, scope_project, None)) is not None and q.artifact_bytes_limit is not None:
                return q.artifact_bytes_limit
        return None

    async def list_managed_artifacts(
        self, principal: s.Principal, *, org_id: str, project_id: str, kind: str | None = None, limit: int = 1000
    ) -> list[s.ManagedArtifactRecord]:
        self._auth(principal, s.Permission.READ, org_id, project_id)
        async with self.repository.transaction() as tx:
            return await tx.list_managed_artifacts(org_id=org_id, project_id=project_id, kind=kind, limit=limit)
