# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Closed external-evidence sample for P8 soak receipts and its expiring slot."""

from __future__ import annotations

import math
import time
import typing as tp
from dataclasses import dataclass

from eyvan.soak_contract import MAX_SAFE_COUNTER, require_opaque_id

EXTERNAL_EVIDENCE_SCHEMA: tp.Final[str] = "eyvan.soak.external-evidence.v1"
EXTERNAL_EVIDENCE_COUNTERS: tp.Final[tuple[str, ...]] = (
    "rss_bytes",
    "fd_count",
    "database_bytes",
    "provider_inventory_count",
)
EXTERNAL_EVIDENCE_FLAGS: tp.Final[tuple[str, ...]] = ("spend_reconciled", "cleanup_complete")
EXTERNAL_EVIDENCE_MEASURED_FIELDS: tp.Final[tuple[str, ...]] = tuple(
    sorted((*EXTERNAL_EVIDENCE_COUNTERS, *EXTERNAL_EVIDENCE_FLAGS))
)
EXTERNAL_EVIDENCE_FIELDS: tp.Final[tuple[str, ...]] = (
    "schema",
    "proof_id",
    "rss_bytes",
    "fd_count",
    "database_bytes",
    "spend_reconciled",
    "provider_inventory_count",
    "cleanup_complete",
)
_EXTERNAL_EVIDENCE_FIELD_SET: tp.Final[frozenset[str]] = frozenset(EXTERNAL_EVIDENCE_FIELDS)
MAX_EVIDENCE_BODY_BYTES: tp.Final[int] = 4_096
DEFAULT_EVIDENCE_MAX_AGE_S: tp.Final[float] = 300.0


def _counter(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_SAFE_COUNTER:
        raise ValueError(f"{name} must be a bounded non-negative integer")
    return value


def _flag(value: object, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


@dataclass(frozen=True, order=True, slots=True)
class ExternalEvidenceSample:
    """One complete, proof-bound external measurement of the control plane."""

    proof_id: str
    rss_bytes: int
    fd_count: int
    database_bytes: int
    spend_reconciled: bool
    provider_inventory_count: int
    cleanup_complete: bool

    def __post_init__(self) -> None:
        require_opaque_id("proof_id", self.proof_id)
        for name in EXTERNAL_EVIDENCE_COUNTERS:
            _counter(getattr(self, name), name=name)
        for name in EXTERNAL_EVIDENCE_FLAGS:
            _flag(getattr(self, name), name=name)

    def as_dict(self) -> dict[str, object]:
        """Return the closed eight-key document in canonical wire order."""
        return {"schema": EXTERNAL_EVIDENCE_SCHEMA, **{n: getattr(self, n) for n in EXTERNAL_EVIDENCE_FIELDS[1:]}}

    @classmethod
    def from_dict(cls, value: object) -> ExternalEvidenceSample:
        """Parse one closed eight-key document without coercing any field."""
        if not isinstance(value, dict) or set(value) != _EXTERNAL_EVIDENCE_FIELD_SET:
            raise ValueError("external evidence has an invalid closed schema")
        if value["schema"] != EXTERNAL_EVIDENCE_SCHEMA:
            raise ValueError("external evidence names an unsupported schema")
        return cls(**{name: tp.cast(tp.Any, value[name]) for name in EXTERNAL_EVIDENCE_FIELDS[1:]})


def build_external_evidence_sample(
    proof_id: str,
    *,
    rss_bytes: int | None,
    fd_count: int | None,
    database_bytes: int | None,
    spend_reconciled: bool | None,
    provider_inventory_count: int | None,
    cleanup_complete: bool | None,
) -> tuple[ExternalEvidenceSample | None, tuple[str, ...]]:
    """Assemble a complete sample, or return sorted unmeasured field names."""
    require_opaque_id("proof_id", proof_id)
    values = (rss_bytes, fd_count, database_bytes, spend_reconciled, provider_inventory_count, cleanup_complete)
    measured: dict[str, tp.Any] = dict(zip(EXTERNAL_EVIDENCE_FIELDS[2:], values, strict=True))
    unmeasured = tuple(sorted(name for name, value in measured.items() if value is None))
    return (None, unmeasured) if unmeasured else (ExternalEvidenceSample(proof_id=proof_id, **measured), ())


@dataclass(frozen=True, slots=True)
class _StoredEvidence:
    sample: ExternalEvidenceSample
    monotonic_s: float
    wall_s: float


class SoakEvidenceStore:
    """In-process single slot for the latest external evidence sample with dual-clock expiry."""

    def __init__(
        self,
        *,
        max_age_s: float = DEFAULT_EVIDENCE_MAX_AGE_S,
        monotonic: tp.Callable[[], float] = time.monotonic,
        wall: tp.Callable[[], float] = time.time,
    ) -> None:
        if isinstance(max_age_s, bool) or not isinstance(max_age_s, (int, float)):
            raise ValueError("the soak evidence freshness bound must be a number")
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("the soak evidence freshness bound must be finite and positive")
        self._max_age_s, self._monotonic, self._wall = float(max_age_s), monotonic, wall
        self._stored: _StoredEvidence | None = None

    @property
    def max_age_s(self) -> float:
        """How old a stored sample may be before it reads as absent."""
        return self._max_age_s

    def record(self, sample: ExternalEvidenceSample) -> None:
        """Atomically replace the stored sample with ``sample``."""
        if not isinstance(sample, ExternalEvidenceSample):
            raise TypeError("only a parsed external evidence sample may be stored")
        self._stored = _StoredEvidence(sample=sample, monotonic_s=self._monotonic(), wall_s=self._wall())

    def age_s(self) -> float | None:
        """Return the stored sample's dual-clock age in seconds, or ``None`` if empty."""
        if (s := self._stored) is None:
            return None
        return max(0.0, self._monotonic() - s.monotonic_s, self._wall() - s.wall_s)

    def latest(self, *, proof_id: str) -> ExternalEvidenceSample | None:
        """Return the stored sample if bound to ``proof_id`` and within ``max_age_s``."""
        if (s := self._stored) is None or s.sample.proof_id != proof_id:
            return None
        return None if (age := self.age_s()) is None or age > self._max_age_s else s.sample


__all__ = (
    "DEFAULT_EVIDENCE_MAX_AGE_S",
    "EXTERNAL_EVIDENCE_COUNTERS",
    "EXTERNAL_EVIDENCE_FIELDS",
    "EXTERNAL_EVIDENCE_FLAGS",
    "EXTERNAL_EVIDENCE_MEASURED_FIELDS",
    "EXTERNAL_EVIDENCE_SCHEMA",
    "MAX_EVIDENCE_BODY_BYTES",
    "ExternalEvidenceSample",
    "SoakEvidenceStore",
    "build_external_evidence_sample",
)
