# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unrecoverable host-fault signature recognition and replacement budget helpers."""

from __future__ import annotations

import json
import os
import re
import typing as tp
from dataclasses import dataclass
from datetime import datetime

from eyvan._internal.compat import UTC, StrEnum

EVIDENCE_LIMIT = 320
HOST_FAULT_AUDIT_ENTITY = "host_fault"
HOST_FAULT_HOST_QUARANTINED = "cell.host_fault_quarantined"
HOST_FAULT_REPLACEMENT_DECLINED = "cell.host_fault_replacement_declined"
HOST_FAULT_REASON = "host_fault"
_DEFAULT_REPLACEMENTS, _DEFAULT_WINDOW_S = 0, 3600.0
_RANK_REPORT = re.compile(r"(?:^|; )rank (\d+)=[A-Za-z_]+(?:: |(?=; )|$)")
_MARKER = re.compile(
    r"^code=(?P<code>[a-z0-9_]+) workload=(?P<workload>\S+) generation=(?P<generation>\d+) "
    r"at=(?P<at>\S+) evidence=(?P<evidence>.*)$",
    re.S,
)


class HostFaultCode(StrEnum):
    TPU_IOMMU_GROUP_UNAVAILABLE = "tpu_iommu_group_unavailable"
    TPU_VFIO_DEVICE_UNAVAILABLE = "tpu_vfio_device_unavailable"
    TPU_SYSTEM_INIT_FAILED = "tpu_system_init_failed"
    TPU_INITIALIZATION_FAILED = "tpu_initialization_failed"
    ACCELERATOR_ABSENT = "accelerator_absent"


def _phrase(literal: str) -> re.Pattern[str]:
    return re.compile(re.escape(literal) + r"(?![ \t]*[\w-])")


@dataclass(frozen=True, slots=True)
class HostFaultSignature:
    code: HostFaultCode
    pattern: re.Pattern[str]
    diagnosis: str


HOST_FAULT_SIGNATURES: tuple[HostFaultSignature, ...] = (
    HostFaultSignature(
        HostFaultCode.TPU_IOMMU_GROUP_UNAVAILABLE,
        _phrase("Couldn't open iommu group"),
        "the host kernel would not hand this machine's TPU IOMMU group to userspace",
    ),
    HostFaultSignature(
        HostFaultCode.TPU_VFIO_DEVICE_UNAVAILABLE,
        _phrase("open(/dev/vfio"),
        "the VFIO device node backing this machine's accelerator could not be opened",
    ),
    HostFaultSignature(
        HostFaultCode.TPU_SYSTEM_INIT_FAILED,
        _phrase("Failed to initialize TPU system"),
        "the TPU runtime could not bring this machine's chips up",
    ),
    HostFaultSignature(
        HostFaultCode.TPU_INITIALIZATION_FAILED,
        _phrase("TPU initialization failed"),
        "the TPU runtime reported this machine's accelerator initialization as failed",
    ),
    HostFaultSignature(
        HostFaultCode.ACCELERATOR_ABSENT,
        _phrase("No accelerator found"),
        "the runtime enumerated this machine and found no accelerator attached",
    ),
)

_DELIBERATELY_ABSENT: tp.Mapping[str, str] = {
    "Device or resource busy": (
        "the usual cause is another process still holding libtpu -- a previous attempt of the same workload "
        "that has not exited yet. Replacing the host hides a leak in the workload."
    ),
    "RESOURCE_EXHAUSTED": (
        "an out-of-memory verdict about the computation that was asked for, "
        "not about the machine that was asked to run it."
    ),
    "Failed to connect to coordinator": (
        "says a peer or the network did not answer. On a cold gang start it means a rank is still booting, "
        "which is W2's deadline, not a broken host."
    ),
    "UNAVAILABLE: Socket closed": (
        "a transport failure. It describes the path to the host, and Eyvan already has a vocabulary "
        "-- LOST, INDETERMINATE -- for not being able to reach one."
    ),
    "libtpu.so already in use": (
        "another process on this host owns the accelerator. That process is usually Eyvan's own previous unit; "
        "killing the machine is the wrong half of the problem."
    ),
    "XlaRuntimeError": (
        "the base class of nearly every JAX runtime error, including ones raised by user code. "
        "Matching it would promote most failing workloads to bad machines."
    ),
}
_SIGNATURES_BY_CODE = {sig.code: sig for sig in HOST_FAULT_SIGNATURES}


@dataclass(frozen=True, slots=True)
class HostFault:
    code: HostFaultCode
    evidence: str

    @property
    def diagnosis(self) -> str:
        return _SIGNATURES_BY_CODE[self.code].diagnosis


def match_host_fault(text: str | None) -> HostFault | None:
    """Return the earliest-offset host fault in ``text``, breaking ties by table order."""
    if not text:
        return None
    best: tuple[int, int, HostFaultSignature] | None = None
    for idx, sig in enumerate(HOST_FAULT_SIGNATURES):
        if (found := sig.pattern.search(text)) is not None and (best is None or (found.start(), idx) < best[:2]):
            best = (found.start(), idx, sig)
    if best is None:
        return None
    start, end = text.rfind("\n", 0, best[0]) + 1, text.find("\n", best[0])
    return HostFault(best[2].code, (text[start:] if end < 0 else text[start:end]).strip()[:EVIDENCE_LIMIT])


def split_rank_reports(message: str | None) -> tuple[tuple[int, str], ...]:
    if not message or not (headers := list(_RANK_REPORT.finditer(message))):
        return ()
    return tuple(
        (int(h.group(1)), message[h.end() : (headers[i + 1].start() if i + 1 < len(headers) else len(message))].strip())
        for i, h in enumerate(headers)
    )


def host_faults_by_rank(message: str | None) -> dict[int, HostFault]:
    return {rank: fault for rank, text in split_rank_reports(message) if (fault := match_host_fault(text)) is not None}


@dataclass(frozen=True, slots=True)
class HostFaultProof:
    code: HostFaultCode
    evidence: str
    workload_id: str
    generation: int
    observed_at: datetime

    @property
    def diagnosis(self) -> str:
        return _SIGNATURES_BY_CODE[self.code].diagnosis


def format_host_fault_marker(fault: HostFault, *, workload_id: str, generation: int, observed_at: datetime) -> str:
    if observed_at.tzinfo is None:
        raise ValueError("a host fault marker requires a timezone-aware timestamp")
    marker = (
        f"code={fault.code.value} workload={workload_id} generation={generation} "
        f"at={observed_at.astimezone(UTC).isoformat()} evidence={json.dumps(fault.evidence)}"
    )
    return marker[:2048]


def parse_host_fault_marker(reason: str | None, detail: str | None) -> HostFaultProof | None:
    if reason != HOST_FAULT_REASON or not detail or (found := _MARKER.match(detail)) is None:
        return None
    try:
        code, observed_at, evidence = (
            HostFaultCode(found.group("code")),
            datetime.fromisoformat(found.group("at")),
            json.loads(found.group("evidence")),
        )
    except ValueError:
        return None
    if not isinstance(evidence, str) or observed_at.tzinfo is None:
        return None
    return HostFaultProof(code, evidence, found.group("workload"), int(found.group("generation")), observed_at)


@dataclass(frozen=True, slots=True)
class HostReplacementBudget:
    max_replacements: int = _DEFAULT_REPLACEMENTS
    window_s: float = _DEFAULT_WINDOW_S

    def __post_init__(self) -> None:
        if self.max_replacements < 0:
            raise ValueError("host replacement budget must not be negative")
        if self.window_s <= 0:
            raise ValueError("host replacement window must be positive")

    @property
    def enabled(self) -> bool:
        return self.max_replacements > 0

    @classmethod
    def from_env(cls) -> HostReplacementBudget:
        b, w = os.getenv("EYVAN_HOST_REPLACEMENT_BUDGET"), os.getenv("EYVAN_HOST_REPLACEMENT_WINDOW_S")
        return cls(_DEFAULT_REPLACEMENTS if b is None else int(b), _DEFAULT_WINDOW_S if w is None else float(w))


def host_replacement_budget_from_settings(settings: tp.Any) -> HostReplacementBudget:
    b, w = getattr(settings, "host_replacement_budget", None), getattr(settings, "host_replacement_window_s", None)
    return HostReplacementBudget.from_env() if (b is None or w is None) else HostReplacementBudget(int(b), float(w))


def host_replacement_scope(pool_id: str | None, provider: str, zone: str) -> str:
    return f"pool:{pool_id}" if pool_id else f"unpooled:{provider}/{zone}"


__all__ = (
    "EVIDENCE_LIMIT",
    "HOST_FAULT_AUDIT_ENTITY",
    "HOST_FAULT_HOST_QUARANTINED",
    "HOST_FAULT_REASON",
    "HOST_FAULT_REPLACEMENT_DECLINED",
    "HOST_FAULT_SIGNATURES",
    "HostFault",
    "HostFaultCode",
    "HostFaultProof",
    "HostFaultSignature",
    "HostReplacementBudget",
    "format_host_fault_marker",
    "host_faults_by_rank",
    "host_replacement_scope",
    "match_host_fault",
    "parse_host_fault_marker",
    "split_rank_reports",
)
