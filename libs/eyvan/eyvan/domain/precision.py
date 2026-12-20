# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Offline index of reviewed precision evidence. No hardware or dtype inference."""

from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

_Identifier = Annotated[str, Field(max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:+-]*$")]


class RuntimeProfile(BaseModel):
    """Fixed inputs shared by an exact lookup and a configuration search."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", revalidate_instances="always")

    model: str = Field(max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:+-]*(/[A-Za-z0-9][A-Za-z0-9_.:+-]*)*$")
    model_revision: _Identifier
    runtime_revision: _Identifier
    trainer: Literal["pretrain", "sft", "dpo", "orpo", "grpo", "inference"]
    backend: _Identifier
    kernel: _Identifier
    parameters: int = Field(ge=1, le=10**15)
    hidden_size: int = Field(ge=1, le=10**6)
    num_layers: int = Field(ge=1, le=10**6)


class PrecisionTarget(RuntimeProfile):
    """Every field participates in the exact capability key."""

    accelerator_type: _Identifier
    weight_dtype: _Identifier
    activation_dtype: _Identifier
    kv_dtype: _Identifier
    mode: Literal["standard", "qat"]
    sequence_length: int = Field(ge=1, le=10**7)
    global_batch_size: int = Field(ge=1, le=10**7)


class PrecisionEvidence(BaseModel):
    """A reviewed outcome; optional measurements never determine capability."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", revalidate_instances="always", allow_inf_nan=False
    )

    org_id: _Identifier
    project_id: _Identifier
    target: PrecisionTarget
    status: Literal["native_verified", "unsupported", "fallback", "simulated"]
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selected_backend: _Identifier
    selected_kernel: _Identifier
    peak_memory_bytes: int | None = Field(default=None, ge=0)
    throughput: float | None = Field(default=None, ge=0)
    benchmark: _Identifier | None = None
    quality: float | None = None
    baseline: float | None = None

    @model_validator(mode="after")
    def check_native(self) -> Self:
        if self.status == "native_verified":
            if self.target.mode == "qat":
                raise ValueError("QAT simulation cannot establish native precision support")
            if self.selected_backend != self.target.backend or self.selected_kernel != self.target.kernel:
                raise ValueError("native evidence must match the requested backend and kernel")
        return self


class PrecisionMatrix:
    """Tenant-scoped evidence supplied by the reviewer, never by the lookup caller."""

    def __init__(self, evidence: Iterable[PrecisionEvidence] = ()) -> None:
        self._entries: dict[tuple[str, str, PrecisionTarget], PrecisionEvidence] = {}
        for item in evidence:
            entry = PrecisionEvidence.model_validate(item)
            key = (entry.org_id, entry.project_id, entry.target)
            if key in self._entries:
                raise ValueError("duplicate precision evidence for the same organization, project and target")
            self._entries[key] = entry

    def lookup(self, org_id: str, project_id: str, target: PrecisionTarget) -> dict[str, object]:
        entry = self._entries.get((org_id, project_id, PrecisionTarget.model_validate(target)))
        if entry is None:
            return {"status": "unverified"}
        return entry.model_dump(exclude={"org_id", "project_id", "target"}, exclude_none=True)
