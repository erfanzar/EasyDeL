# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from collections import OrderedDict

from eyvan.server.service._control_plane.shared import (
    ConflictError,
    InputError,
    InvalidManagedArtifactURI,
    ManagedArtifactConflictError,
    ManagedArtifactOperationInconclusiveError,
    ManagedArtifactRecord,
    ManagedArtifactState,
    ManagedArtifactVersionMismatchError,
    ManagedArtifactWriteInconclusiveError,
    NotFoundError,
    UnavailableError,
    asyncio,
    hashlib,
    timedelta,
    utcnow,
)

#: Minimum elapsed time between durable ``last_accessed_at`` updates for the
#: same artifact. Updating on every read caused log replay (100+ chunks) and
#: dashboard auto-refresh to issue hundreds of full JSON commits and fsyncs.
_ARTIFACT_ACCESS_STAMP_INTERVAL = timedelta(hours=1)

#: Bounded in-memory LRU cache for immutable versioned log-replay chunks
#: (``record_access=False``). Keyed by ``(org, project, uri, object_version, sha256)``
#: and always revalidated against the live ledger row so deleted or quarantined
#: objects are never served from cache.
_REPLAY_CACHE_MAX_BYTES = 16 * 1024 * 1024
_REPLAY_CACHE_MAX_ENTRY_BYTES = 512 * 1024


class _ImmutableReplayCache:
    """Byte-bounded LRU cache of verified immutable artifact payloads."""

    __slots__ = ("_bytes", "_entries", "_max_bytes")

    def __init__(self, max_bytes: int = _REPLAY_CACHE_MAX_BYTES) -> None:
        self._entries: OrderedDict[tuple[str, str, str, str, str], bytes] = OrderedDict()
        self._bytes = 0
        self._max_bytes = max_bytes

    def get(self, key: tuple[str, str, str, str, str]) -> bytes | None:
        payload = self._entries.get(key)
        if payload is not None:
            self._entries.move_to_end(key)
        return payload

    def put(self, key: tuple[str, str, str, str, str], payload: bytes) -> None:
        size = len(payload)
        if size > _REPLAY_CACHE_MAX_ENTRY_BYTES or size > self._max_bytes:
            return
        existing = self._entries.pop(key, None)
        if existing is not None:
            self._bytes -= len(existing)
        while self._entries and self._bytes + size > self._max_bytes:
            _old_key, old_payload = self._entries.popitem(last=False)
            self._bytes -= len(old_payload)
        self._entries[key] = payload
        self._bytes += size


class ArtifactIoMixin:
    """Transactional artifact io operations."""

    async def upload_managed_artifact(
        self,
        *,
        org_id: str,
        project_id: str,
        uri: str,
        payload: bytes,
        sha256: str | None = None,
        actor: str = "system:artifact-upload",
    ) -> ManagedArtifactRecord:
        """Reserve, conditionally write, and generation-CAS activate one object."""

        if self.artifact_store is None:
            raise InputError("a versioned managed artifact store is not configured")
        digest = hashlib.sha256(payload).hexdigest()
        if sha256 is not None and sha256 != digest:
            raise InputError("managed artifact digest does not match its payload")
        reserved = await self.reserve_managed_artifact_upload(
            org_id=org_id,
            project_id=project_id,
            uri=uri,
            size_bytes=len(payload),
            sha256=digest,
            actor=actor,
        )
        if reserved.state is ManagedArtifactState.ACTIVE:
            assert reserved.object_version is not None
            try:
                current_bytes = await asyncio.to_thread(
                    self.artifact_store.get_versioned,
                    uri,
                    org_id=org_id,
                    project_id=project_id,
                    object_version=reserved.object_version,
                )
            except FileNotFoundError as exc:
                await self._quarantine_managed_artifact(
                    org_id=org_id,
                    project_id=project_id,
                    uri=uri,
                    record_generation=reserved.record_generation,
                    reason="active physical object is absent during upload replay",
                    actor=actor,
                )
                raise ConflictError("active managed artifact bytes are absent") from exc
            except ManagedArtifactVersionMismatchError as exc:
                await self._quarantine_managed_artifact(
                    org_id=org_id,
                    project_id=project_id,
                    uri=uri,
                    record_generation=reserved.record_generation,
                    reason="active physical object changed during upload replay",
                    actor=actor,
                    object_version=(None if exc.current_metadata is None else exc.current_metadata.object_version),
                    observed_size_bytes=(None if exc.current_metadata is None else exc.current_metadata.size_bytes),
                )
                raise ConflictError("active managed artifact version changed") from exc
            except ManagedArtifactConflictError as exc:
                await self._quarantine_managed_artifact(
                    org_id=org_id,
                    project_id=project_id,
                    uri=uri,
                    record_generation=reserved.record_generation,
                    reason="active physical bytes disagree with their URI",
                    actor=actor,
                    object_version=(None if exc.current_metadata is None else exc.current_metadata.object_version),
                    observed_size_bytes=(None if exc.current_metadata is None else exc.current_metadata.size_bytes),
                )
                raise ConflictError("active managed artifact bytes disagree with their ledger") from exc
            except (ManagedArtifactOperationInconclusiveError, InvalidManagedArtifactURI, OSError) as exc:
                raise UnavailableError("managed artifact replay verification is inconclusive") from exc
            if current_bytes.payload != payload:
                await self._quarantine_managed_artifact(
                    org_id=org_id,
                    project_id=project_id,
                    uri=uri,
                    record_generation=reserved.record_generation,
                    reason="active physical bytes disagree with their ledger",
                    actor=actor,
                    object_version=current_bytes.metadata.object_version,
                    observed_size_bytes=current_bytes.metadata.size_bytes,
                )
                raise ConflictError("active managed artifact bytes disagree with their ledger")
            async with self.repository.transaction() as tx:
                current = await tx.get_managed_artifact(org_id, project_id, uri)
                if (
                    current is None
                    or current.state is not ManagedArtifactState.ACTIVE
                    or current.record_generation != reserved.record_generation
                    or current.object_version != reserved.object_version
                    or current.object_version != current_bytes.metadata.object_version
                ):
                    raise ConflictError("managed artifact lifecycle changed during upload replay")
                renewed_at = utcnow()
                renewed = current.model_copy(update={"upload_started_at": renewed_at, "updated_at": renewed_at})
                await tx.put_managed_artifact(renewed)
                return renewed
        try:
            written = await asyncio.to_thread(
                self.artifact_store.put_versioned,
                uri,
                payload,
                org_id=org_id,
                project_id=project_id,
            )
        except ManagedArtifactConflictError as exc:
            await self._quarantine_managed_artifact(
                org_id=org_id,
                project_id=project_id,
                uri=uri,
                record_generation=reserved.record_generation,
                reason="physical object contains different bytes",
                actor=actor,
                object_version=(None if exc.current_metadata is None else exc.current_metadata.object_version),
                observed_size_bytes=(None if exc.current_metadata is None else exc.current_metadata.size_bytes),
            )
            raise ConflictError("managed artifact physical object conflicts with the reservation") from exc
        except (
            ManagedArtifactWriteInconclusiveError,
            ManagedArtifactOperationInconclusiveError,
            ManagedArtifactVersionMismatchError,
            InvalidManagedArtifactURI,
            OSError,
        ) as exc:
            raise UnavailableError("managed artifact write is inconclusive; retry or reconcile the reservation") from exc

        # Do not physically clean up after an activation CAS failure here. A
        # retry may already have activated the same immutable provider version,
        # and no lock may span the storage call needed to distinguish that race.
        # Bounded inventory/reconciliation owns any genuinely orphaned object.
        return await self.activate_managed_artifact_upload(
            org_id=org_id,
            project_id=project_id,
            uri=uri,
            record_generation=reserved.record_generation,
            metadata=written.metadata,
            actor=actor,
        )

    async def read_managed_artifact(
        self,
        *,
        org_id: str,
        project_id: str,
        uri: str,
        record_access: bool = True,
    ) -> bytes:
        """Read only an active row's exact version and revalidate before return."""

        if self.artifact_store is None:
            raise InputError("a versioned managed artifact store is not configured")
        async with self._read_session() as tx:
            record = await tx.get_managed_artifact(org_id, project_id, uri)
            if record is None or record.state is ManagedArtifactState.DELETED:
                raise NotFoundError(f"managed artifact {uri!r} was not found")
            if record.state is not ManagedArtifactState.ACTIVE or record.object_version is None:
                raise ConflictError(f"managed artifact {uri!r} is {record.state.value} and cannot be read")
        cache: _ImmutableReplayCache | None = None
        cache_key: tuple[str, str, str, str, str] | None = None
        if not record_access and record.sha256:
            cache = getattr(self, "_immutable_replay_cache", None)
            if cache is None:
                cache = _ImmutableReplayCache()
                self._immutable_replay_cache = cache
            cache_key = (org_id, project_id, uri, record.object_version, record.sha256)
            cached_payload = cache.get(cache_key)
            if cached_payload is not None:
                return cached_payload
        try:
            observed = await asyncio.to_thread(
                self.artifact_store.get_versioned,
                uri,
                org_id=org_id,
                project_id=project_id,
                object_version=record.object_version,
            )
        except FileNotFoundError as exc:
            await self._quarantine_managed_artifact(
                org_id=org_id,
                project_id=project_id,
                uri=uri,
                record_generation=record.record_generation,
                reason="active physical object is absent",
                actor="system:artifact-read",
            )
            raise NotFoundError(f"managed artifact {uri!r} was not found") from exc
        except ManagedArtifactVersionMismatchError as exc:
            await self._quarantine_managed_artifact(
                org_id=org_id,
                project_id=project_id,
                uri=uri,
                record_generation=record.record_generation,
                reason="active physical object version changed",
                actor="system:artifact-read",
                object_version=(None if exc.current_metadata is None else exc.current_metadata.object_version),
                observed_size_bytes=(None if exc.current_metadata is None else exc.current_metadata.size_bytes),
            )
            raise ConflictError("managed artifact version changed outside the lifecycle") from exc
        except ManagedArtifactConflictError as exc:
            await self._quarantine_managed_artifact(
                org_id=org_id,
                project_id=project_id,
                uri=uri,
                record_generation=record.record_generation,
                reason="active physical bytes disagree with their URI",
                actor="system:artifact-read",
                object_version=(None if exc.current_metadata is None else exc.current_metadata.object_version),
                observed_size_bytes=(None if exc.current_metadata is None else exc.current_metadata.size_bytes),
            )
            raise ConflictError("managed artifact bytes disagree with their ledger") from exc
        except (ManagedArtifactOperationInconclusiveError, InvalidManagedArtifactURI, OSError) as exc:
            raise UnavailableError("managed artifact read is inconclusive") from exc

        if (
            observed.metadata.size_bytes != record.size_bytes
            or observed.metadata.sha256 != record.sha256
            or hashlib.sha256(observed.payload).hexdigest() != record.sha256
        ):
            await self._quarantine_managed_artifact(
                org_id=org_id,
                project_id=project_id,
                uri=uri,
                record_generation=record.record_generation,
                reason="active physical bytes disagree with their ledger",
                actor="system:artifact-read",
                object_version=observed.metadata.object_version,
                observed_size_bytes=observed.metadata.size_bytes,
            )
            raise ConflictError("managed artifact bytes disagree with their ledger")

        async with self._read_session() as tx:
            current = await tx.get_managed_artifact(org_id, project_id, uri)
        if (
            current is None
            or current.state is not ManagedArtifactState.ACTIVE
            or current.record_generation != record.record_generation
            or current.object_version != observed.metadata.object_version
        ):
            raise ConflictError("managed artifact lifecycle changed while it was read")
        now = utcnow()
        should_stamp = record_access and (
            current.last_accessed_at is None or (now - current.last_accessed_at) >= _ARTIFACT_ACCESS_STAMP_INTERVAL
        )
        if should_stamp:
            async with self.repository.transaction() as tx:
                latest = await tx.get_managed_artifact(org_id, project_id, uri)
                if (
                    latest is None
                    or latest.state is not ManagedArtifactState.ACTIVE
                    or latest.record_generation != record.record_generation
                    or latest.object_version != observed.metadata.object_version
                ):
                    raise ConflictError("managed artifact lifecycle changed while it was read")
                if latest.last_accessed_at is None or (now - latest.last_accessed_at) >= _ARTIFACT_ACCESS_STAMP_INTERVAL:
                    await tx.put_managed_artifact(latest.model_copy(update={"last_accessed_at": now}))
        if cache is not None and cache_key is not None:
            cache.put(cache_key, observed.payload)
        return observed.payload
