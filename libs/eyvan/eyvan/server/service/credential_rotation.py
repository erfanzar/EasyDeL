# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Durable, fenced credential rotation lifecycle across replicas."""

from __future__ import annotations

import typing as tp
import uuid
from datetime import datetime, timedelta

from eyvan.identity.rotation import (
    CredentialRotationBlocked,
    CredentialRotationFenceMismatch,
    CredentialRotationInterleaved,
    CredentialRotationState,
)
from eyvan.records import CredentialRotationRecord, utcnow
from eyvan.server.persistence.base import Repository

SECRET_CAPABILITY_CREDENTIAL: tp.Final = "secret-capability"
_ID_HEX_LENGTH: tp.Final = 28


def new_rotation_id() -> str:
    """Return a rotation ID sized to the 32-character identifier column."""

    return f"rot_{uuid.uuid4().hex[:_ID_HEX_LENGTH]}"


def new_rotation_fence() -> str:
    """Return an unguessable fence token for one rotation."""

    return uuid.uuid4().hex


class CredentialRotationService:
    """Durable, fenced lifecycle for one deployment's signing credentials."""

    def __init__(
        self,
        repository: Repository,
        *,
        clock: tp.Callable[[], datetime] = utcnow,
        id_factory: tp.Callable[[], str] = new_rotation_id,
    ):
        self.repository = repository
        self._clock = clock
        self._id_factory = id_factory

    async def current(self, credential: str) -> CredentialRotationRecord | None:
        """Return the newest recorded rotation of one credential, if any."""

        async with self.repository.transaction() as tx:
            return await tx.latest_credential_rotation(credential)

    async def begin(self, *, credential: str, fence: str, overlap_s: float) -> CredentialRotationRecord:
        """Claim the exclusive right to rotate ``credential``."""

        started_at = self._clock()
        async with self.repository.transaction() as tx:
            latest = await tx.latest_credential_rotation(credential)
            if latest is not None and latest.state is CredentialRotationState.PENDING:
                raise CredentialRotationInterleaved(
                    f"credential {credential!r} already has a rotation to generation {latest.generation} in flight"
                )
            if latest is not None and latest.state is CredentialRotationState.INCONCLUSIVE:
                raise CredentialRotationBlocked(
                    f"credential {credential!r} has an unresolved rotation to generation {latest.generation} whose "
                    "outcome is unknown; resolve it before rotating again"
                )
            record = CredentialRotationRecord(
                id=self._id_factory(),
                credential=credential,
                generation=(1 if latest is None else latest.generation) + 1,
                fence=fence,
                state=CredentialRotationState.PENDING,
                overlap_s=overlap_s,
                started_at=started_at,
            )
            await tx.put_credential_rotation(record)
            return record

    async def _transition(
        self,
        *,
        credential: str,
        generation: int,
        fence: str,
        expected_state: CredentialRotationState,
        target_state: CredentialRotationState,
        detail: str | None = None,
        set_overlap: bool = False,
        mismatch_label: str = "in flight",
    ) -> CredentialRotationRecord:
        resolved_at = self._clock()
        async with self.repository.transaction() as tx:
            record = await tx.get_credential_rotation(credential, generation)
            if record is None or record.state is not expected_state or record.fence != fence:
                raise CredentialRotationFenceMismatch(
                    f"credential {credential!r} has no {mismatch_label} under this fence"
                )
            update: dict[str, object] = {"state": target_state, "resolved_at": resolved_at}
            if detail is not None:
                update["detail"] = _safe_detail(detail)
            if set_overlap:
                update["previous_not_after"] = resolved_at + timedelta(seconds=record.overlap_s)
            updated = record.model_copy(update=update)
            await tx.put_credential_rotation(updated)
            return updated

    async def commit(self, *, credential: str, generation: int, fence: str) -> CredentialRotationRecord:
        """Record that the new material is installed and retire the old one after overlap."""

        return await self._transition(
            credential=credential,
            generation=generation,
            fence=fence,
            expected_state=CredentialRotationState.PENDING,
            target_state=CredentialRotationState.COMMITTED,
            set_overlap=True,
            mismatch_label=f"rotation to generation {generation} in flight",
        )

    async def abandon(
        self,
        *,
        credential: str,
        generation: int,
        fence: str,
        detail: str = "",
    ) -> CredentialRotationRecord:
        """Record that the rotation definitely did not happen."""

        return await self._transition(
            credential=credential,
            generation=generation,
            fence=fence,
            expected_state=CredentialRotationState.PENDING,
            target_state=CredentialRotationState.ABANDONED,
            detail=detail,
            mismatch_label=f"rotation to generation {generation} in flight",
        )

    async def record_inconclusive(
        self,
        *,
        credential: str,
        generation: int,
        fence: str,
        detail: str = "",
    ) -> CredentialRotationRecord:
        """Record that the rotation outcome could not be observed (fail-closed)."""

        return await self._transition(
            credential=credential,
            generation=generation,
            fence=fence,
            expected_state=CredentialRotationState.PENDING,
            target_state=CredentialRotationState.INCONCLUSIVE,
            detail=detail,
            mismatch_label=f"rotation to generation {generation} in flight",
        )

    async def resolve(
        self,
        *,
        credential: str,
        generation: int,
        fence: str,
        committed: bool,
        detail: str = "",
    ) -> CredentialRotationRecord:
        """Close an inconclusive rotation with an operator-established outcome."""

        return await self._transition(
            credential=credential,
            generation=generation,
            fence=fence,
            expected_state=CredentialRotationState.INCONCLUSIVE,
            target_state=CredentialRotationState.COMMITTED if committed else CredentialRotationState.ABANDONED,
            detail=detail,
            set_overlap=committed,
            mismatch_label=f"inconclusive rotation to generation {generation} held",
        )


def _safe_detail(detail: str) -> str:
    text = "" if detail is None else str(detail)
    return "".join(ch for ch in text if ch.isprintable())[:512]


__all__ = (
    "SECRET_CAPABILITY_CREDENTIAL",
    "CredentialRotationService",
    "new_rotation_fence",
    "new_rotation_id",
)
