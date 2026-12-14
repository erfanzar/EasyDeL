# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan.server.service._control_plane import shared as s

_EXACT_READ_ERRORS = (
    OSError,
    s.art.ManagedArtifactConflictError,
    s.art.ManagedArtifactOperationInconclusiveError,
    s.art.ManagedArtifactVersionMismatchError,
    ValueError,
)


def _classify_inventory(record, observed) -> s.rec.ArtifactInventoryStatus:
    if record is None:
        if observed is None:
            raise s.ConflictError("artifact inventory changed during observation; rerun the dry-run")
        return s.rec.ArtifactInventoryStatus.PHYSICAL_ONLY
    if observed is None:
        return s.rec.ArtifactInventoryStatus.INDEX_ONLY
    if record.size_bytes != observed.size_bytes:
        return s.rec.ArtifactInventoryStatus.SIZE_MISMATCH
    if record.state in {s.ManagedArtifactState.ACTIVE, s.ManagedArtifactState.DELETING} and (
        record.object_version != observed.object_version
    ):
        return s.rec.ArtifactInventoryStatus.VERSION_MISMATCH
    return s.rec.ArtifactInventoryStatus.MATCHED


async def _verify_exact_objects(
    store, org_id: str, project_id: str, entries
) -> tuple[s.art.ManagedArtifactObjectMetadata, ...]:
    if not isinstance(store, s.ManagedArtifactVersionedStore):
        raise s.art.ManagedArtifactInventoryError("lifecycle reconciliation requires exact-version reads")
    validated: list[s.art.ManagedArtifactObjectMetadata] = []
    for entry in entries:
        if entry.status is not s.rec.ArtifactInventoryStatus.PHYSICAL_ONLY and not (
            entry.status is s.rec.ArtifactInventoryStatus.MATCHED
            and entry.lifecycle_state is s.ManagedArtifactState.QUARANTINED
        ):
            continue
        assert entry.observed_size_bytes is not None and entry.observed_object_version is not None
        expected = s.art.ManagedArtifactObjectMetadata(
            uri=entry.uri, size_bytes=entry.observed_size_bytes, object_version=entry.observed_object_version
        )
        ref = s.art.parse_managed_uri(entry.uri)
        try:
            exact = await s.asyncio.to_thread(
                store.get_versioned,
                entry.uri,
                org_id=org_id,
                project_id=project_id,
                object_version=expected.object_version,
            )
        except _EXACT_READ_ERRORS as exc:
            raise s.art.ManagedArtifactInventoryError(f"could not verify exact inventory object {entry.uri!r}") from exc
        if (
            exact.metadata != expected
            or exact.metadata.sha256 is None
            or len(exact.payload) != expected.size_bytes
            or s.hashlib.sha256(exact.payload).hexdigest() != exact.metadata.sha256
        ):
            raise s.ConflictError(f"artifact {entry.uri!r} changed while its exact bytes were verified; rerun inventory")
        if ref.kind in s.art.CONTENT_ADDRESSED_KINDS and exact.metadata.sha256 != ref.object_id:
            raise s.ConflictError(f"content-addressed artifact {entry.uri!r} does not match its URI digest")
        validated.append(exact.metadata)
    for expected in validated:
        if await s.asyncio.to_thread(store.stat, expected.uri, org_id=org_id, project_id=project_id) != expected:
            raise s.ConflictError(f"artifact {expected.uri!r} changed after the dry-run observation; rerun inventory")
    return tuple(validated)


class ArtifactInventoryMixin:
    """Transactional artifact inventory, usage, and hold operations."""

    async def inventory_managed_artifacts(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        cursor: str | None = None,
        limit: int = 100,
        reindex_missing: bool = False,
        acknowledge_scope: str | None = None,
    ) -> s.rec.ArtifactInventoryReport:
        self._auth(principal, s.Permission.MANAGE_PROJECT if reindex_missing else s.Permission.READ, org_id, project_id)
        store = self.inventory_store
        if store is None and isinstance(self.artifact_store, s.ManagedArtifactInventoryStore):
            store = self.artifact_store
        if store is None:
            raise s.InputError("the configured managed artifact store does not support bounded inventory")
        self._require_limit(limit, s.art.MAX_MANAGED_ARTIFACT_INVENTORY_PAGE_SIZE, "inventory")
        if cursor is not None:
            try:
                s.art.parse_managed_uri(cursor)
            except ValueError as exc:
                raise s.InputError("artifact inventory cursor must be a canonical managed artifact URI") from exc
        if reindex_missing and acknowledge_scope != f"{org_id}/{project_id}":
            raise s.InputError(
                f"reindexing missing artifact metadata requires acknowledge_scope={f'{org_id}/{project_id}'!r}; "
                "run the report-only inventory first"
            )
        physical_page = await s.asyncio.to_thread(
            store.list_scope, org_id=org_id, project_id=project_id, cursor=cursor, limit=limit
        )
        async with self.repository.transaction() as tx:
            indexed_page = await tx.list_managed_artifacts_page(
                org_id=org_id, project_id=project_id, after_uri=cursor, limit=limit + 1
            )
        physical = {i.uri: i for i in physical_page.objects}
        indexed = {i.uri: i for i in indexed_page}
        union = sorted(set(physical) | set(indexed))
        selected = union[:limit]
        has_more = len(union) > limit or physical_page.next_cursor is not None or len(indexed_page) > limit
        entries: list[s.rec.ArtifactInventoryEntry] = []
        for uri in selected:
            rec = indexed.get(uri)
            obs = physical.get(uri)
            if obs is None and rec is not None:
                obs = await s.asyncio.to_thread(store.stat, uri, org_id=org_id, project_id=project_id)
            entries.append(
                s.rec.ArtifactInventoryEntry(
                    uri=uri,
                    status=_classify_inventory(rec, obs),
                    indexed_size_bytes=None if rec is None else rec.size_bytes,
                    observed_size_bytes=None if obs is None else obs.size_bytes,
                    lifecycle_state=None if rec is None else rec.state,
                    indexed_object_version=None if rec is None else rec.object_version,
                    observed_object_version=None if obs is None else obs.object_version,
                )
            )
        reindexed = 0
        if reindex_missing:
            validated = await _verify_exact_objects(store, org_id, project_id, entries)
            added = await self._reindex_observed_artifacts(principal, org_id, project_id, validated)
            reindexed = len(added)
            entries = [e.model_copy(update={"reindexed": e.uri in added}) for e in entries]
        return s.rec.ArtifactInventoryReport(
            org_id=org_id,
            project_id=project_id,
            entries=tuple(entries),
            next_cursor=selected[-1] if has_more and selected else None,
            dry_run=not reindex_missing,
            reindexed_count=reindexed,
        )

    async def _reindex_observed_artifacts(self, principal, org_id: str, project_id: str, metadata) -> frozenset[str]:
        if not metadata:
            return frozenset()
        now = s.utcnow()
        updated_uris = set()
        async with self.repository.transaction() as tx:
            cands = []
            for obs in metadata:
                existing = await tx.get_managed_artifact(org_id, project_id, obs.uri)
                if existing is None:
                    cands.append((obs, s.art.parse_managed_uri(obs.uri), None))
                elif existing.state is s.ManagedArtifactState.QUARANTINED:
                    if existing.size_bytes != obs.size_bytes or (
                        existing.sha256 is not None and existing.sha256 != obs.sha256
                    ):
                        raise s.ConflictError(
                            f"quarantined artifact {obs.uri!r} disagrees with the exact physical object"
                        )
                    cands.append((obs, s.art.parse_managed_uri(obs.uri), existing))
            added_bytes = sum(obs.size_bytes for obs, _, ex in cands if ex is None)
            await self._check_artifact_quota(
                tx, org_id, project_id, added_bytes, subject="reindexing observed artifacts"
            )
            for obs, ref, existing in cands:
                ev = {
                    "size_bytes": obs.size_bytes,
                    "object_version": obs.object_version,
                    "record_generation": 1 if existing is None else existing.record_generation,
                }
                upd = {
                    "state": s.ManagedArtifactState.ACTIVE,
                    "size_bytes": obs.size_bytes,
                    "sha256": obs.sha256,
                    "object_version": obs.object_version,
                    "updated_at": now,
                    "activated_at": now,
                    "quarantine_reason": None,
                }
                if existing is not None:
                    await self._transition_artifact(tx, principal, existing, "artifact.inventory_reconciled", upd, ev)
                else:
                    rec = s.ManagedArtifactRecord(
                        uri=obs.uri,
                        kind=ref.kind.value,
                        org_id=org_id,
                        project_id=project_id,
                        record_generation=1,
                        created_at=now,
                        **upd,
                    )
                    await tx.put_managed_artifact(rec)
                    await self._audit_artifact(
                        tx, principal, rec, "artifact.inventory_reindexed", ev, states=(None, rec.state.value)
                    )
                updated_uris.add(obs.uri)
        return frozenset(updated_uris)

    async def artifact_usage(
        self, principal: s.Principal, *, org_id: str, project_id: str | None = None
    ) -> s.rec.ArtifactUsage:
        self._auth(principal, s.Permission.READ, org_id, project_id)
        async with self.repository.transaction() as tx:
            quota = None if project_id is None else await self._artifact_quota(tx, org_id=org_id, project_id=project_id)
            return s.rec.ArtifactUsage(
                org_id=org_id,
                project_id=project_id,
                artifact_count=await tx.count_managed_artifacts(org_id=org_id, project_id=project_id),
                stored_bytes=await tx.sum_managed_artifact_bytes(org_id=org_id, project_id=project_id),
                quota_bytes=quota,
            )

    async def hold_artifact(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        uri: str,
        reason: str,
        expires_at: s.datetime | None = None,
    ) -> s.ManagedArtifactRecord:
        self._auth(principal, s.Permission.MANAGE_PROJECT, org_id, project_id)
        if expires_at is not None and expires_at.utcoffset() is None:
            raise s.InputError("artifact hold expiry must include a timezone")
        if expires_at is not None and expires_at <= s.utcnow():
            raise s.InputError("artifact hold expiry must be in the future")
        async with self.repository.transaction() as tx:
            rec = await self._require_indexed_artifact(tx, org_id, project_id, uri)
            if rec.state is not s.ManagedArtifactState.ACTIVE:
                raise s.ConflictError(f"artifact {uri!r} is {rec.state.value} and cannot be held")
            hold = s.rec.ArtifactHold(reason=reason, held_by=principal.subject, expires_at=expires_at)
            held = rec.model_copy(update={"hold": hold, "updated_at": s.utcnow()})
            await tx.put_managed_artifact(held)
            ev = {"reason": reason, "expires_at": expires_at.isoformat() if expires_at else None}
            await self._audit_artifact(tx, principal, held, "artifact.held", ev)
            return held

    async def release_artifact_hold(
        self, principal: s.Principal, *, org_id: str, project_id: str, uri: str
    ) -> s.ManagedArtifactRecord:
        self._auth(principal, s.Permission.MANAGE_PROJECT, org_id, project_id)
        async with self.repository.transaction() as tx:
            rec = await self._require_indexed_artifact(tx, org_id, project_id, uri)
            if rec.state in {s.ManagedArtifactState.DELETING, s.ManagedArtifactState.DELETED}:
                raise s.ConflictError(f"artifact {uri!r} is {rec.state.value}; retry after reconciliation")
            if rec.hold is None:
                return rec
            released = rec.model_copy(update={"hold": None, "updated_at": s.utcnow()})
            await tx.put_managed_artifact(released)
            ev = {"previous_holder": rec.hold.held_by, "previous_reason": rec.hold.reason}
            await self._audit_artifact(tx, principal, released, "artifact.hold_released", ev)
            return released
