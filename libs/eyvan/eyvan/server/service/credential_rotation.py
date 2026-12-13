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
    return f"rot_{uuid.uuid4().hex[:_ID_HEX_LENGTH]}"


def new_rotation_fence() -> str:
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
        async with self.repository.transaction() as tx:
            return await tx.latest_credential_rotation(credential)

    async def begin(self, *, credential: str, fence: str, overlap_s: float) -> CredentialRotationRecord:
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
        credential: str,
        generation: int,
        fence: str,
        expected: CredentialRotationState,
        target: CredentialRotationState,
        *,
        detail: str | None = None,
        set_overlap: bool = False,
        label: str,
    ) -> CredentialRotationRecord:
        resolved_at = self._clock()
        async with self.repository.transaction() as tx:
            record = await tx.get_credential_rotation(credential, generation)
            if record is None or record.state is not expected or record.fence != fence:
                raise CredentialRotationFenceMismatch(f"credential {credential!r} has no {label} under this fence")
            update: dict[str, object] = {"state": target, "resolved_at": resolved_at}
            if detail is not None:
                update["detail"] = "".join(ch for ch in ("" if detail is None else str(detail)) if ch.isprintable())[
                    :512
                ]
            if set_overlap:
                update["previous_not_after"] = resolved_at + timedelta(seconds=record.overlap_s)
            updated = record.model_copy(update=update)
            await tx.put_credential_rotation(updated)
            return updated

    async def commit(self, *, credential: str, generation: int, fence: str) -> CredentialRotationRecord:
        return await self._transition(
            credential,
            generation,
            fence,
            CredentialRotationState.PENDING,
            CredentialRotationState.COMMITTED,
            set_overlap=True,
            label=f"rotation to generation {generation} in flight",
        )

    async def abandon(
        self, *, credential: str, generation: int, fence: str, detail: str = ""
    ) -> CredentialRotationRecord:
        return await self._transition(
            credential,
            generation,
            fence,
            CredentialRotationState.PENDING,
            CredentialRotationState.ABANDONED,
            detail=detail,
            label=f"rotation to generation {generation} in flight",
        )

    async def record_inconclusive(
        self, *, credential: str, generation: int, fence: str, detail: str = ""
    ) -> CredentialRotationRecord:
        return await self._transition(
            credential,
            generation,
            fence,
            CredentialRotationState.PENDING,
            CredentialRotationState.INCONCLUSIVE,
            detail=detail,
            label=f"rotation to generation {generation} in flight",
        )

    async def resolve(
        self, *, credential: str, generation: int, fence: str, committed: bool, detail: str = ""
    ) -> CredentialRotationRecord:
        return await self._transition(
            credential,
            generation,
            fence,
            CredentialRotationState.INCONCLUSIVE,
            CredentialRotationState.COMMITTED if committed else CredentialRotationState.ABANDONED,
            detail=detail,
            set_overlap=committed,
            label=f"inconclusive rotation to generation {generation} held",
        )


__all__ = ("SECRET_CAPABILITY_CREDENTIAL", "CredentialRotationService", "new_rotation_fence", "new_rotation_id")
