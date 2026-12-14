# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fenced, overlap-bounded credential rotation that fails closed on inconclusive outcomes."""

from __future__ import annotations

import math
import time
import typing as tp
from dataclasses import dataclass

from eyvan._internal.compat import StrEnum

MINIMUM_CREDENTIAL_BYTES: tp.Final = 32


class CredentialRotationState(StrEnum):
    PENDING = "pending"
    COMMITTED = "committed"
    ABANDONED = "abandoned"
    INCONCLUSIVE = "inconclusive"


RESOLVED_ROTATION_STATES: tp.Final = frozenset({CredentialRotationState.COMMITTED, CredentialRotationState.ABANDONED})


class CredentialRotationError(RuntimeError):
    """Base error for credential rotation refusals."""


class CredentialRotationInterleaved(CredentialRotationError):
    """A second rotation was begun while one was still in flight."""


class CredentialRotationFenceMismatch(CredentialRotationError):
    """A rotation was resolved by something other than the fence that began it."""


class CredentialRotationBlocked(CredentialRotationError):
    """An unresolved inconclusive rotation is holding this credential closed."""


@dataclass(frozen=True, slots=True)
class CredentialEpoch:
    generation: int
    not_after: float | None = None

    def is_live(self, now: float) -> bool:
        return self.not_after is None or now < self.not_after


def _require_material(material: bytes) -> bytes:
    if not isinstance(material, bytes) or len(material) < MINIMUM_CREDENTIAL_BYTES:
        raise ValueError(f"credential material must contain at least {MINIMUM_CREDENTIAL_BYTES} bytes")
    return material


def _require_fence(fence: str) -> str:
    if not isinstance(fence, str) or not fence or fence != fence.strip():
        raise ValueError("a credential rotation requires a non-empty trimmed fence")
    if len(fence) > 64:
        raise ValueError("a credential rotation fence must be at most 64 characters")
    return fence


def _require_overlap(overlap_s: float) -> float:
    if isinstance(overlap_s, bool) or not isinstance(overlap_s, (int, float)):
        raise ValueError("a credential rotation overlap must be a number of seconds")
    if not math.isfinite(val := float(overlap_s)) or val < 0:
        raise ValueError("a credential rotation overlap must be finite and non-negative")
    return val


class CapabilityKeyring(tp.Protocol):
    def signing_material(self) -> bytes: ...
    def verification_materials(self) -> tuple[bytes, ...]: ...


class StaticCredential:
    __slots__ = ("_material",)

    def __init__(self, material: bytes):
        self._material = _require_material(material)

    def signing_material(self) -> bytes:
        return self._material

    def verification_materials(self) -> tuple[bytes, ...]:
        return (self._material,)

    def __repr__(self) -> str:
        return "StaticCredential()"


class RotatingCredential:
    """Fenced rotating credential with absolute retirement times and fail-closed state."""

    __slots__ = ("_clock", "_epochs", "_pending_fence", "_pending_generation", "_state")

    def __init__(self, material: bytes, *, generation: int = 1, clock: tp.Callable[[], float] = time.time):
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
            raise ValueError("a credential generation must be a positive integer")
        self._clock = clock
        self._epochs: list[tuple[CredentialEpoch, bytes]] = [(CredentialEpoch(generation), _require_material(material))]
        self._state: CredentialRotationState | None = None
        self._pending_fence: str | None = None
        self._pending_generation: int | None = None

    @property
    def generation(self) -> int:
        return self._epochs[0][0].generation

    @property
    def rotation_state(self) -> CredentialRotationState | None:
        return self._state

    @property
    def pending_generation(self) -> int | None:
        return self._pending_generation if self._state is CredentialRotationState.PENDING else None

    def epochs(self) -> tuple[CredentialEpoch, ...]:
        now = self._clock()
        return tuple(e for e, _ in self._epochs if e.is_live(now))

    def verification_materials(self) -> tuple[bytes, ...]:
        now = self._clock()
        return tuple(m for e, m in self._epochs if e.is_live(now))

    def _require_not_blocked(self, action: str) -> None:
        if self._state is CredentialRotationState.INCONCLUSIVE:
            raise CredentialRotationBlocked(
                f"credential rotation outcome is unknown; resolve the rotation before {action}"
            )

    def signing_material(self) -> bytes:
        self._require_not_blocked("issuing new material")
        return self._epochs[0][1]

    def begin(self, fence: str) -> int:
        fence = _require_fence(fence)
        if self._state is CredentialRotationState.PENDING:
            raise CredentialRotationInterleaved(
                f"credential rotation to generation {self._pending_generation} is already in flight"
            )
        self._require_not_blocked("beginning another")
        self._state, self._pending_fence, self._pending_generation = (
            CredentialRotationState.PENDING,
            fence,
            self.generation + 1,
        )
        return self._pending_generation

    def commit(self, fence: str, material: bytes, *, overlap_s: float) -> CredentialEpoch:
        self._require_state(fence)
        overlap, material = _require_overlap(overlap_s), _require_material(material)
        assert self._pending_generation is not None
        retired = CredentialEpoch(self.generation, self._clock() + overlap)
        self._epochs = [
            (CredentialEpoch(self._pending_generation), material),
            (retired, self._epochs[0][1]),
            *self._epochs[1:],
        ]
        self._state, self._pending_fence, self._pending_generation = CredentialRotationState.COMMITTED, None, None
        return retired

    def abandon(self, fence: str) -> None:
        self._require_state(fence)
        self._state, self._pending_fence, self._pending_generation = CredentialRotationState.ABANDONED, None, None

    def mark_inconclusive(self, fence: str) -> None:
        self._require_state(fence)
        self._state = CredentialRotationState.INCONCLUSIVE

    def resolve(self, fence: str, *, material: bytes | None = None, overlap_s: float = 0.0) -> None:
        msg = "no inconclusive credential rotation is held under this fence"
        fence = self._require_state(fence, expected=CredentialRotationState.INCONCLUSIVE, message=msg)
        if material is not None:
            _require_material(material)
            _require_overlap(overlap_s)
        self._state = CredentialRotationState.PENDING
        if material is None:
            self.abandon(fence)
        else:
            self.commit(fence, material, overlap_s=overlap_s)

    def _require_state(
        self,
        fence: str,
        *,
        expected: CredentialRotationState = CredentialRotationState.PENDING,
        message: str = "no credential rotation is in flight under this fence",
    ) -> str:
        fence = _require_fence(fence)
        if self._state is not expected or self._pending_fence != fence:
            raise CredentialRotationFenceMismatch(message)
        return fence

    def __repr__(self) -> str:
        state = "never-rotated" if self._state is None else str(self._state)
        return f"RotatingCredential(generation={self.generation}, state={state}, epochs={len(self._epochs)})"
