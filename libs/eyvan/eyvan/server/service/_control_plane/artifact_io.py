# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from collections import OrderedDict

from eyvan.server.service._control_plane import shared as s

_ARTIFACT_ACCESS_STAMP_INTERVAL = s.timedelta(hours=1)
_REPLAY_CACHE_MAX_BYTES = 16 * 1024 * 1024
_REPLAY_CACHE_MAX_ENTRY_BYTES = 512 * 1024
_READ_INCONCLUSIVE = (s.art.ManagedArtifactOperationInconclusiveError, s.art.InvalidManagedArtifactURI, OSError)
_WRITE_INCONCLUSIVE = (
    s.art.ManagedArtifactWriteInconclusiveError,
    s.art.ManagedArtifactVersionMismatchError,
    *_READ_INCONCLUSIVE,
)


class _ImmutableReplayCache:
    """Byte-bounded LRU cache of verified immutable artifact payloads."""

    __slots__ = ("_bytes", "_entries", "_max_bytes")

    def __init__(self, max_bytes: int = _REPLAY_CACHE_MAX_BYTES) -> None:
        self._entries: OrderedDict[tuple[str, str, str, str, str], bytes] = OrderedDict()
        self._bytes = 0
        self._max_bytes = max_bytes

    def get(self, key: tuple[str, str, str, str, str]) -> bytes | None:
        if (payload := self._entries.get(key)) is not None:
            self._entries.move_to_end(key)
        return payload

    def put(self, key: tuple[str, str, str, str, str], payload: bytes) -> None:
        size = len(payload)
        if size > _REPLAY_CACHE_MAX_ENTRY_BYTES or size > self._max_bytes:
            return
        if (existing := self._entries.pop(key, None)) is not None:
            self._bytes -= len(existing)
        while self._entries and self._bytes + size > self._max_bytes:
            self._bytes -= len(self._entries.popitem(last=False)[1])
        self._entries[key] = payload
        self._bytes += size


def _require_active_same(row, rec, object_version: str | None, msg: str) -> s.ManagedArtifactRecord:
    if (
        row is None
        or row.state is not s.ManagedArtifactState.ACTIVE
        or row.record_generation != rec.record_generation
        or row.object_version != object_version
    ):
        raise s.ConflictError(msg)
    return row


def _needs_stamp(rec: s.ManagedArtifactRecord, now: s.datetime) -> bool:
    return rec.last_accessed_at is None or (now - rec.last_accessed_at) >= _ARTIFACT_ACCESS_STAMP_INTERVAL


async def _get_versioned(service, rec: s.ManagedArtifactRecord, *, actor: str, is_replay: bool, preview: bool = False):
    assert rec.object_version is not None
    try:
        return await s.asyncio.to_thread(
            service.artifact_store.get_versioned,
            rec.uri,
            org_id=rec.org_id,
            project_id=rec.project_id,
            object_version=rec.object_version,
        )
    except FileNotFoundError as exc:
        if preview:
            raise s.NotFoundError("Managed artifact is unavailable for preview") from exc
        if is_replay:
            await service._quarantine_record(rec, "active physical object is absent during upload replay", actor)
            raise s.ConflictError("active managed artifact bytes are absent") from exc
        await service._quarantine_record(rec, "active physical object is absent", actor)
        raise s.NotFoundError(f"managed artifact {rec.uri!r} was not found") from exc
    except s.art.ManagedArtifactVersionMismatchError as exc:
        reason = (
            "active physical object changed during upload replay"
            if is_replay
            else "active physical object version changed"
        )
        msg = (
            "active managed artifact version changed"
            if is_replay
            else "managed artifact version changed outside the lifecycle"
        )
        if not preview:
            await service._quarantine_record(rec, reason, actor, exc.current_metadata)
        raise s.ConflictError(msg) from exc
    except s.art.ManagedArtifactConflictError as exc:
        if not preview:
            await service._quarantine_record(
                rec, "active physical bytes disagree with their URI", actor, exc.current_metadata
            )
        raise s.ConflictError(
            f"{'active ' if is_replay else ''}managed artifact bytes disagree with their ledger"
        ) from exc
    except _READ_INCONCLUSIVE as exc:
        raise s.UnavailableError(
            f"managed artifact {'replay verification' if is_replay else 'read'} is inconclusive"
        ) from exc


class ArtifactIoMixin:
    """Transactional artifact upload and verified-version read operations."""

    async def upload_managed_artifact(
        self,
        *,
        org_id: str,
        project_id: str,
        uri: str,
        payload: bytes,
        sha256: str | None = None,
        actor: str = "system:artifact-upload",
    ) -> s.ManagedArtifactRecord:
        store = self._require_artifact_store()
        digest = s.hashlib.sha256(payload).hexdigest()
        if sha256 is not None and sha256 != digest:
            raise s.InputError("managed artifact digest does not match its payload")
        reserved = await self.reserve_managed_artifact_upload(
            org_id=org_id, project_id=project_id, uri=uri, size_bytes=len(payload), sha256=digest, actor=actor
        )
        if reserved.state is s.ManagedArtifactState.ACTIVE:
            current_bytes = await _get_versioned(self, reserved, actor=actor, is_replay=True)
            if current_bytes.payload != payload:
                await self._quarantine_record(
                    reserved, "active physical bytes disagree with their ledger", actor, current_bytes.metadata
                )
                raise s.ConflictError("active managed artifact bytes disagree with their ledger")
            async with self.repository.transaction() as tx:
                cur = _require_active_same(
                    await tx.get_managed_artifact(org_id, project_id, uri),
                    reserved,
                    reserved.object_version,
                    "managed artifact lifecycle changed during upload replay",
                )
                if cur.object_version != current_bytes.metadata.object_version:
                    raise s.ConflictError("managed artifact lifecycle changed during upload replay")
                now = s.utcnow()
                renewed = cur.model_copy(update={"upload_started_at": now, "updated_at": now})
                await tx.put_managed_artifact(renewed)
                return renewed
        try:
            written = await s.asyncio.to_thread(store.put_versioned, uri, payload, org_id=org_id, project_id=project_id)
        except s.art.ManagedArtifactConflictError as exc:
            await self._quarantine_record(
                reserved, "physical object contains different bytes", actor, exc.current_metadata
            )
            raise s.ConflictError("managed artifact physical object conflicts with the reservation") from exc
        except _WRITE_INCONCLUSIVE as exc:
            raise s.UnavailableError(
                "managed artifact write is inconclusive; retry or reconcile the reservation"
            ) from exc
        return await self.activate_managed_artifact_upload(
            org_id=org_id,
            project_id=project_id,
            uri=uri,
            record_generation=reserved.record_generation,
            metadata=written.metadata,
            actor=actor,
        )

    async def read_managed_artifact(
        self, *, org_id: str, project_id: str, uri: str, record_access: bool = True, preview: bool = False
    ) -> bytes:
        """Preview verifies physical bytes without updating stamps, caches or quarantine state."""
        self._require_artifact_store()
        async with self._read_session() as tx:
            rec = await tx.get_managed_artifact(org_id, project_id, uri)
            if rec is None or rec.state is s.ManagedArtifactState.DELETED:
                raise s.NotFoundError(f"managed artifact {uri!r} was not found")
            if rec.state is not s.ManagedArtifactState.ACTIVE or rec.object_version is None:
                raise s.ConflictError(f"managed artifact {uri!r} is {rec.state.value} and cannot be read")
        cache: _ImmutableReplayCache | None = None
        cache_key = None
        if not preview and not record_access and rec.sha256:
            if (cache := getattr(self, "_immutable_replay_cache", None)) is None:
                cache = self._immutable_replay_cache = _ImmutableReplayCache()
            cache_key = (org_id, project_id, uri, rec.object_version, rec.sha256)
            if (cached := cache.get(cache_key)) is not None:
                return cached
        obs = await _get_versioned(self, rec, actor="system:artifact-read", is_replay=False, preview=preview)
        if (
            obs.metadata.size_bytes != rec.size_bytes
            or obs.metadata.sha256 != rec.sha256
            or s.hashlib.sha256(obs.payload).hexdigest() != rec.sha256
        ):
            if not preview:
                await self._quarantine_record(
                    rec, "active physical bytes disagree with their ledger", "system:artifact-read", obs.metadata
                )
            raise s.ConflictError("managed artifact bytes disagree with their ledger")
        msg = "managed artifact lifecycle changed while it was read"
        ver = obs.metadata.object_version
        async with self._read_session() as tx:
            cur = _require_active_same(await tx.get_managed_artifact(org_id, project_id, uri), rec, ver, msg)
        now = s.utcnow()
        if not preview and record_access and _needs_stamp(cur, now):
            async with self.repository.transaction() as tx:
                latest = _require_active_same(await tx.get_managed_artifact(org_id, project_id, uri), rec, ver, msg)
                if _needs_stamp(latest, now):
                    await tx.put_managed_artifact(latest.model_copy(update={"last_accessed_at": now}))
        if cache is not None and cache_key is not None:
            cache.put(cache_key, obs.payload)
        return obs.payload
