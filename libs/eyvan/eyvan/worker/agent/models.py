# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Versioned wire models for control-plane to cell-agent operations."""

from __future__ import annotations

import re
import typing as tp
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator
from pydantic import JsonValue as PydanticJsonValue

from eyvan._internal.compat import StrEnum
from eyvan._internal.correlation_ids import CORRELATION_ID_WIRE_PATTERN
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.base import CapacityProviderFailureCode, ExecutionWorkloadStatus
from eyvan.records import MAX_CELL_STAGE_ASSET_LENGTH

WireJsonObject: tp.TypeAlias = dict[str, PydanticJsonValue]
_SHA256_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class AgentModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class _FrozenAgentModel(AgentModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class MutationConflictCode(StrEnum):
    DRIVER_BUSY = "driver_busy"
    STALE_MUTATION = "stale_mutation"


class MutationConflict(_FrozenAgentModel):
    detail: str = Field(min_length=1)
    code: MutationConflictCode


class CapacityProviderFailure(_FrozenAgentModel):
    detail: str = Field(min_length=1)
    code: CapacityProviderFailureCode


class AgentCapabilities(_FrozenAgentModel):
    provider: str
    executor: str
    accelerator_types: tuple[str, ...]
    capacity_classes: tuple[str, ...]
    capacity_backends: tuple[str, ...] = ()
    supports_checkpoint: bool
    supports_callables: bool
    supports_exec: bool
    max_gang_replicas: int | None
    resource_enforcement: str


class AgentBuild(_FrozenAgentModel):
    version: str
    origin: str
    origin_detail: str = ""
    source_digest: str | None = None
    digest_detail: str = ""
    file_count: int = 0
    python: str
    platform: str


class NativeWorkerHealth(_FrozenAgentModel):
    status: tp.Literal["ok"]
    runtime: tp.Literal["native-worker"]


class MutationModel(AgentModel):
    idempotency_key: str = Field(min_length=1, max_length=256)
    generation: int = Field(ge=0)
    fencing_token: str = Field(min_length=1, max_length=512)
    correlation_id: str | None = Field(default=None, pattern=CORRELATION_ID_WIRE_PATTERN)

    @model_serializer(mode="wrap")
    def _wire_document(self, handler):
        document = handler(self)
        if self.correlation_id is None:
            document.pop("correlation_id", None)
        return document


class CapacityRequest(AgentModel):
    mutation: MutationModel
    desired: WireJsonObject


class WorkloadRequest(AgentModel):
    mutation: MutationModel
    spec: WireJsonObject


class GangWorkloadMember(AgentModel):
    cell_id: str = Field(min_length=1, max_length=96)
    agent_endpoint: str = Field(min_length=1, max_length=2048)
    mutation: MutationModel

    @model_validator(mode="after")
    def validate_values(self) -> GangWorkloadMember:
        if self.cell_id != self.cell_id.strip():
            raise ValueError("gang member cell_id must be trimmed")
        if self.agent_endpoint != self.agent_endpoint.strip():
            raise ValueError("gang member agent_endpoint must be trimmed")
        try:
            endpoint = urlsplit(self.agent_endpoint)
        except ValueError as exc:
            raise ValueError("gang member agent_endpoint must be a valid URL") from exc
        if not endpoint.scheme or not endpoint.netloc:
            raise ValueError("gang member agent_endpoint must be an absolute URL with a scheme and host")
        return self


class _GangMembersModel(AgentModel):
    members: tuple[GangWorkloadMember, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_members(self) -> tp.Self:
        cell_ids = tuple(m.cell_id for m in self.members)
        if len(cell_ids) != len(set(cell_ids)):
            raise ValueError("gang member cell IDs must be unique")
        if len({m.agent_endpoint for m in self.members}) != 1:
            raise ValueError("native workload gangs require every member to use the same agent_endpoint")
        if len({m.mutation.generation for m in self.members}) != 1:
            raise ValueError("native workload gang member generations must match")
        return self


class GangWorkloadRequest(_GangMembersModel):
    spec: WireJsonObject


class WorkloadMutationRequest(AgentModel):
    mutation: MutationModel


class GangWorkloadMutationRequest(_GangMembersModel):
    pass


class CheckpointRequest(WorkloadMutationRequest):
    hook: str = Field(min_length=1)
    output_uri: str | None = None


class _ReclaimNoticeFields(AgentModel):
    reason: str = Field(min_length=1, max_length=500)
    requested_by: str | None = Field(default=None, max_length=256)
    deadline_at: str | None = Field(default=None, max_length=128)
    deadline_epoch_s: float | None = Field(default=None, ge=0)
    grace_seconds: int = Field(default=600, ge=1, le=86_400)
    policy: tp.Literal["requeue", "stop"] = "requeue"
    checkpoint_uri: str | None = Field(default=None, max_length=2048)
    workload_id: str | None = Field(default=None, max_length=96)


class ReclaimNoticeRequest(WorkloadMutationRequest, _ReclaimNoticeFields):
    pass


class GangReclaimNoticeRequest(GangWorkloadMutationRequest, _ReclaimNoticeFields):
    pass


class ExecRequest(AgentModel):
    command: tuple[str, ...] = Field(min_length=1)
    timeout_s: float = Field(default=30.0, gt=0, le=600)
    runtime_rank: int | None = Field(default=None, ge=0, le=9_999, strict=True)


class AgentObservation(AgentModel):
    cell_id: str
    state: CapacityStatus
    generation: int
    execution_endpoint: str | None = None
    detail: str = ""
    metadata: WireJsonObject = Field(default_factory=dict)
    observed_tpu_vms: int | None = Field(default=None, ge=1)
    runtime_process_count: int | None = Field(default=None, ge=1, le=10_000)
    failure_code: CapacityProviderFailureCode | None = None


class WorkloadObservation(AgentModel):
    remote_id: str
    status: ExecutionWorkloadStatus
    message: str = ""
    checkpoint_uri: str | None = None


class WorkloadReference(AgentModel):
    remote_id: str = Field(min_length=1)


class CellIngressPortsRequest(AgentModel):
    ports: tuple[int, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def validate_ports(self) -> CellIngressPortsRequest:
        for port in self.ports:
            if isinstance(port, bool) or not 1 <= port <= 65535:
                raise ValueError("ingress ports must be integers between 1 and 65535")
        return self


class CellIngressPortsResponse(_FrozenAgentModel):
    cell_id: str = Field(min_length=1, max_length=96)
    ports: tuple[int, ...] = ()


class CellStageAction(StrEnum):
    MEASURE = "measure"
    STAGE = "stage"
    EVICT = "evict"


class CellStageVerdict(StrEnum):
    OK = "ok"
    REFUSED = "refused"
    INCONCLUSIVE = "inconclusive"


class NativeStageActionRequest(AgentModel):
    action: CellStageAction
    asset: str = Field(min_length=1, max_length=MAX_CELL_STAGE_ASSET_LENGTH)
    max_bytes: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_values(self) -> tp.Self:
        if self.asset != self.asset.strip():
            raise ValueError("a staged asset must be trimmed")
        if "\x00" in self.asset:
            raise ValueError("a staged asset must not contain NUL bytes")
        return self


class CellStageActionRequest(NativeStageActionRequest):
    mutation: MutationModel


class CellStageActionResult(_FrozenAgentModel):
    asset: str = Field(min_length=1, max_length=MAX_CELL_STAGE_ASSET_LENGTH)
    action: CellStageAction
    verdict: CellStageVerdict
    size_bytes: int = Field(default=0, ge=0)
    digest: str | None = None
    detail: str = Field(default="", max_length=2048)
    path: str | None = Field(default=None, max_length=4096)

    @model_validator(mode="after")
    def validate_values(self) -> CellStageActionResult:
        if self.digest is not None and _SHA256_DIGEST.fullmatch(self.digest) is None:
            raise ValueError("a stage digest must be sha256:<64 lowercase hex characters>")
        if self.verdict is not CellStageVerdict.OK and (self.size_bytes or self.digest is not None):
            raise ValueError("only a completed stage action may report observed bytes")
        return self
