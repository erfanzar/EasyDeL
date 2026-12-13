# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s

_RESERVE_CONFLICTS = {
    s.ManagedArtifactState.ACTIVE: "an immutable managed artifact is already active with different bytes",
    s.ManagedArtifactState.PENDING_UPLOAD: "a different managed artifact upload already owns this reservation",
    s.ManagedArtifactState.DELETING: "managed artifact deletion is in progress; retry after reconciliation",
    s.ManagedArtifactState.QUARANTINED: "managed artifact ownership is quarantined; reconcile it before upload",
}


class ArtifactAdmissionMixin:
    """Transactional artifact upload reservation, activation, and quarantine operations."""

    def _require_artifact_store(self):
        if self.artifact_store is None:
            raise s.InputError("a versioned managed artifact store is not configured")
        return self.artifact_store

    @staticmethod
    def _require_limit(limit: int, maximum: int, label: str) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= maximum:
            raise s.InputError(f"artifact {label} limit must be between 1 and {maximum}")

    @staticmethod
    def _deleted_artifact_update(now: s.datetime, *, clear_claim: bool = False) -> dict[str, s.tp.Any]:
        extra = {"deletion_claim_id": None, "deletion_started_at": None, "hold": None} if clear_claim else {}
        return {
            "state": s.ManagedArtifactState.DELETED,
            "size_bytes": 0,
            "updated_at": now,
            "deleted_at": now,
            "quarantine_reason": None,
            **extra,
        }

    @staticmethod
    async def _require_indexed_artifact(tx, org_id: str, project_id: str, uri: str) -> s.ManagedArtifactRecord:
        if (rec := await tx.get_managed_artifact(org_id, project_id, uri)) is None:
            raise s.NotFoundError(f"artifact {uri!r} is not indexed in {org_id}/{project_id}")
        return rec

    async def _check_artifact_quota(
        self, tx, org_id: str, project_id: str, add_bytes: int, *, prior_charge: int = 0, subject: str = "artifact"
    ) -> None:
        quota = await self._artifact_quota(tx, org_id=org_id, project_id=project_id)
        projected = await tx.sum_managed_artifact_bytes(org_id=org_id, project_id=project_id) - prior_charge + add_bytes
        if quota is not None and projected > quota:
            raise s.InputError(
                f"{subject} would put {org_id}/{project_id} at {projected} bytes, above its {quota}-byte artifact quota"
            )

    async def _audit_artifact(
        self, tx, actor, rec: s.ManagedArtifactRecord, action: str, payload=None, *, states=None
    ) -> None:
        sc = (rec.org_id, rec.project_id)
        await self._audit_scoped(tx, actor, "artifact", rec.uri[:256], action, payload, scope=sc, states=states)

    async def _transition_artifact(
        self, tx, actor, cur: s.ManagedArtifactRecord, action: str, updates: dict[str, s.tp.Any], payload=None
    ) -> s.ManagedArtifactRecord:
        updated = s._artifact_record_update(cur, updates)
        await tx.put_managed_artifact(updated)
        await self._audit_artifact(tx, actor, updated, action, payload, states=(cur.state.value, updated.state.value))
        return updated

    async def index_managed_artifact(
        self, *, org_id: str, project_id: str, uri: str, size_bytes: int, sha256: str | None = None
    ) -> s.ManagedArtifactRecord:
        ref = s.art.parse_managed_uri(uri)
        now = s.utcnow()
        async with self.repository.transaction() as tx:
            if (existing := await tx.get_managed_artifact(org_id, project_id, uri)) is not None:
                return existing
            await self._check_artifact_quota(tx, org_id, project_id, size_bytes)
            record = s.ManagedArtifactRecord(
                uri=uri,
                kind=ref.kind.value,
                org_id=org_id,
                project_id=project_id,
                state=s.ManagedArtifactState.QUARANTINED,
                record_generation=1,
                size_bytes=size_bytes,
                sha256=sha256,
                created_at=now,
                updated_at=now,
                quarantine_reason="object version was not supplied by the physical store",
            )
            await tx.put_managed_artifact(record)
            return record

    async def reserve_managed_artifact_upload(
        self,
        *,
        org_id: str,
        project_id: str,
        uri: str,
        size_bytes: int,
        sha256: str,
        actor: str = "system:artifact-upload",
    ) -> s.ManagedArtifactRecord:
        ref = s.art.parse_managed_uri(uri)
        if ref.kind in s.art.CONTENT_ADDRESSED_KINDS and sha256 != ref.object_id:
            raise s.InputError("managed artifact digest does not match its content-addressed URI")
        now = s.utcnow()
        async with self.repository.transaction() as tx:
            if (existing := await tx.get_managed_artifact(org_id, project_id, uri)) is not None:
                if existing.state in {s.ManagedArtifactState.ACTIVE, s.ManagedArtifactState.PENDING_UPLOAD} and (
                    existing.size_bytes,
                    existing.sha256,
                ) == (size_bytes, sha256):
                    return existing
                if (msg := _RESERVE_CONFLICTS.get(existing.state)) is not None:
                    raise s.ConflictError(msg)
            await self._check_artifact_quota(
                tx, org_id, project_id, size_bytes, prior_charge=0 if existing is None else existing.charged_bytes
            )
            gen = 1 if existing is None else existing.record_generation + 1
            carry = (
                {
                    k: getattr(existing, k)
                    for k in ("created_at", "last_accessed_at", "superseded_at", "superseded_by_uri")
                }
                if existing is not None
                else {"created_at": now}
            )
            reserved = s.ManagedArtifactRecord(
                uri=uri,
                kind=ref.kind.value,
                org_id=org_id,
                project_id=project_id,
                state=s.ManagedArtifactState.PENDING_UPLOAD,
                record_generation=gen,
                size_bytes=size_bytes,
                sha256=sha256,
                updated_at=now,
                upload_started_at=now,
                quarantine_reason=None,
                **carry,
            )
            await tx.put_managed_artifact(reserved)
            ev = {"record_generation": gen, "size_bytes": size_bytes}
            await self._audit_artifact(
                tx, actor, reserved, "artifact.upload_reserved", ev, states=(None, reserved.state.value)
            )
            return reserved

    async def activate_managed_artifact_upload(
        self,
        *,
        org_id: str,
        project_id: str,
        uri: str,
        record_generation: int,
        metadata: s.art.ManagedArtifactObjectMetadata,
        actor: str = "system:artifact-upload",
    ) -> s.ManagedArtifactRecord:
        if metadata.uri != uri:
            raise s.ConflictError("physical artifact metadata names a different object")
        if metadata.sha256 is None:
            raise s.ConflictError("physical artifact metadata lacks a backend-observed digest")
        now = s.utcnow()
        async with self.repository.transaction() as tx:
            if (cur := await tx.get_managed_artifact(org_id, project_id, uri)) is None:
                raise s.ConflictError("artifact upload reservation disappeared before activation")
            if cur.state is s.ManagedArtifactState.ACTIVE:
                if (cur.record_generation, cur.object_version, cur.size_bytes, cur.sha256) == (
                    record_generation,
                    metadata.object_version,
                    metadata.size_bytes,
                    metadata.sha256,
                ):
                    return cur
                raise s.ConflictError("artifact upload activation is stale")
            if cur.state is not s.ManagedArtifactState.PENDING_UPLOAD or cur.record_generation != record_generation:
                raise s.ConflictError("artifact upload reservation is stale")
            if cur.size_bytes != metadata.size_bytes:
                raise s.ConflictError("physical artifact size does not match the reservation")
            if cur.sha256 != metadata.sha256:
                raise s.ConflictError("physical artifact digest does not match the reservation")
            upd = {
                "state": s.ManagedArtifactState.ACTIVE,
                "object_version": metadata.object_version,
                "activated_at": now,
                "updated_at": now,
                "quarantine_reason": None,
            }
            ev = {
                "record_generation": record_generation,
                "object_version": metadata.object_version,
                "size_bytes": metadata.size_bytes,
            }
            return await self._transition_artifact(tx, actor, cur, "artifact.upload_activated", upd, ev)

    async def _quarantine_record(self, rec: s.ManagedArtifactRecord, reason: str, actor: str, meta=None):
        now = s.utcnow()
        async with self.repository.transaction() as tx:
            cur = await tx.get_managed_artifact(rec.org_id, rec.project_id, rec.uri)
            if cur is None or cur.record_generation != rec.record_generation:
                return None
            upd = {
                "state": s.ManagedArtifactState.QUARANTINED,
                "size_bytes": cur.size_bytes if meta is None else max(cur.size_bytes, meta.size_bytes),
                "object_version": cur.object_version if meta is None else meta.object_version,
                "updated_at": now,
                **dict.fromkeys(("deletion_claim_id", "deletion_started_at", "deleted_at"), None),
                "quarantine_reason": reason,
            }
            ev = {"record_generation": rec.record_generation, "reason": reason}
            return await self._transition_artifact(tx, actor, cur, "artifact.quarantined", upd, ev)
