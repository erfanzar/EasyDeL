# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared typed request construction for Eyvan SDK clients."""

from __future__ import annotations

import typing as tp

from pydantic import BaseModel

from eyvan._internal.json_types import JsonObject, model_json
from eyvan.artifacts import StoredCallableArtifact
from eyvan.artifacts.managed import ManagedArtifactKind, parse_managed_uri
from eyvan.records import (
    CallableExecution,
    CapacityClass,
    CrossRegionTransferPolicy,
    PriorityBand,
    TpuChipRequest,
    WorkloadSetup,
    WorkloadState,
    WorkspaceRef,
)
from eyvan.sdk.client.jobs import reject_remote_callable_signature, reject_remote_callable_signing_environment
from eyvan.sdk.client.types import QueryParams
from eyvan.server.api.schemas import PoolCallableSubmitRequest, PoolWorkloadSubmitRequest
from eyvan.worker.runtime.callables import CallableArtifact


def pool_request_json(request: BaseModel) -> JsonObject:
    """Serialize a pool request, omitting only server-defaulted top-level fields."""

    document = model_json(request)
    for field_name in set(type(request).model_fields) - request.model_fields_set:
        document.pop(field_name, None)
    return document


def _pool_common_fields(
    model_cls: type[BaseModel],
    *,
    org_id: str,
    project_id: str,
    name: str | None,
    environment: tp.Mapping[str, str] | None,
    secret_mounts: tp.Mapping[str, str] | None,
    metadata: tp.Mapping[str, str] | None,
    max_retries: int,
    max_failure_retries: int,
    max_preemption_retries: int,
    pods: int,
    checkpointable: bool,
    checkpoint_hook: str | None,
    checkpoint_output_uri: str | None,
    can_submit_children: bool,
    priority_band: PriorityBand,
    intra_band_priority: int,
    checkpoint_grace_seconds: int,
    estimated_duration_seconds: int,
    named_assets: tuple[str, ...],
    dependencies: tuple[str, ...],
    tpu_chips: TpuChipRequest | None,
    setup: WorkloadSetup | None,
    reclaim_policy: tp.Literal["requeue", "stop"] | None,
    cross_region_transfer_policy: CrossRegionTransferPolicy | None,
) -> dict[str, tp.Any]:
    """Assemble the shared fields for pool command and callable submit payloads.

    Optional fields (``tpu_chips``, ``setup``, ``reclaim_policy``,
    ``cross_region_transfer_policy``) are included only when explicitly provided
    so :func:`pool_request_json` keeps wire payloads byte-identical when callers
    rely on server defaults.
    """

    fields: dict[str, tp.Any] = {
        "org_id": org_id,
        "project_id": project_id,
        "name": name,
        "environment": dict(environment or {}),
        "secret_mounts": dict(secret_mounts or {}),
        "metadata": dict(metadata or {}),
        "dependencies": dependencies,
        "max_retries": max_retries,
        "max_failure_retries": max_failure_retries,
        "max_preemption_retries": max_preemption_retries,
        "pods": pods,
        "checkpointable": checkpointable,
        "checkpoint_hook": checkpoint_hook,
        "checkpoint_output_uri": checkpoint_output_uri,
        "can_submit_children": can_submit_children,
        "priority_band": priority_band,
        "intra_band_priority": intra_band_priority,
        "checkpoint_grace_seconds": checkpoint_grace_seconds,
        "estimated_duration_seconds": estimated_duration_seconds,
        "named_assets": named_assets,
    }
    if tpu_chips is not None:
        fields["tpu_chips"] = tpu_chips
    if setup is not None:
        fields["setup"] = setup
    if reclaim_policy is not None and "reclaim_policy" in model_cls.model_fields:
        fields["reclaim_policy"] = reclaim_policy
    if cross_region_transfer_policy is not None:
        fields["cross_region_transfer_policy"] = cross_region_transfer_policy
    return fields


def pool_workload_request(
    *,
    org_id: str,
    project_id: str,
    command: str,
    name: str | None,
    environment: tp.Mapping[str, str] | None,
    secret_mounts: tp.Mapping[str, str] | None = None,
    metadata: tp.Mapping[str, str] | None,
    max_retries: int,
    max_failure_retries: int = 0,
    max_preemption_retries: int = 10,
    pods: int = 1,
    zone: str | None = None,
    workspace: WorkspaceRef | None = None,
    checkpointable: bool = False,
    checkpoint_hook: str | None = None,
    checkpoint_output_uri: str | None = None,
    can_submit_children: bool = False,
    priority_band: PriorityBand = PriorityBand.INTERACTIVE,
    intra_band_priority: int = 0,
    checkpoint_grace_seconds: int = 0,
    estimated_duration_seconds: int = 3600,
    named_assets: tuple[str, ...] = (),
    dependencies: tuple[str, ...] = (),
    tpu_chips: TpuChipRequest | None = None,
    setup: WorkloadSetup | None = None,
    reclaim_policy: tp.Literal["requeue", "stop"] | None = None,
    cross_region_transfer_policy: CrossRegionTransferPolicy | None = None,
) -> PoolWorkloadSubmitRequest:
    """Build the shared pool-command request payload."""

    return PoolWorkloadSubmitRequest(
        **_pool_common_fields(
            PoolWorkloadSubmitRequest,
            org_id=org_id,
            project_id=project_id,
            name=name,
            environment=environment,
            secret_mounts=secret_mounts,
            metadata=metadata,
            max_retries=max_retries,
            max_failure_retries=max_failure_retries,
            max_preemption_retries=max_preemption_retries,
            pods=pods,
            checkpointable=checkpointable,
            checkpoint_hook=checkpoint_hook,
            checkpoint_output_uri=checkpoint_output_uri,
            can_submit_children=can_submit_children,
            priority_band=priority_band,
            intra_band_priority=intra_band_priority,
            checkpoint_grace_seconds=checkpoint_grace_seconds,
            estimated_duration_seconds=estimated_duration_seconds,
            named_assets=named_assets,
            dependencies=dependencies,
            tpu_chips=tpu_chips,
            setup=setup,
            reclaim_policy=reclaim_policy,
            cross_region_transfer_policy=cross_region_transfer_policy,
        ),
        command=command,
        zone=zone,
        workspace=workspace,
    )


def pool_callable_request(
    *,
    org_id: str,
    project_id: str,
    accelerator_type: str,
    pods: int,
    capacity_class: CapacityClass,
    execution: CallableExecution,
    name: str | None,
    environment: tp.Mapping[str, str] | None,
    secret_mounts: tp.Mapping[str, str] | None = None,
    metadata: tp.Mapping[str, str] | None,
    max_retries: int,
    max_failure_retries: int = 0,
    max_preemption_retries: int = 10,
    checkpointable: bool = False,
    checkpoint_hook: str | None = None,
    checkpoint_output_uri: str | None = None,
    can_submit_children: bool = False,
    priority_band: PriorityBand = PriorityBand.INTERACTIVE,
    intra_band_priority: int = 0,
    checkpoint_grace_seconds: int = 0,
    estimated_duration_seconds: int = 3600,
    named_assets: tuple[str, ...] = (),
    dependencies: tuple[str, ...] = (),
    atomic: bool = False,
    tpu_chips: TpuChipRequest | None = None,
    setup: WorkloadSetup | None = None,
    reclaim_policy: tp.Literal["requeue", "stop"] | None = None,
    cross_region_transfer_policy: CrossRegionTransferPolicy | None = None,
) -> PoolCallableSubmitRequest:
    """Build the shared pool-callable request payload.

    ``tpu_chips`` is passed to the model only when set, so ``pool_request_json``
    (which drops fields the caller never set) keeps whole-slice requests
    byte-identical to what they were before chip sharing existed.
    """

    reject_remote_callable_signature(execution.signature)
    reject_remote_callable_signing_environment(environment)
    return PoolCallableSubmitRequest(
        **_pool_common_fields(
            PoolCallableSubmitRequest,
            org_id=org_id,
            project_id=project_id,
            name=name,
            environment=environment,
            secret_mounts=secret_mounts,
            metadata=metadata,
            max_retries=max_retries,
            max_failure_retries=max_failure_retries,
            max_preemption_retries=max_preemption_retries,
            pods=pods,
            checkpointable=checkpointable,
            checkpoint_hook=checkpoint_hook,
            checkpoint_output_uri=checkpoint_output_uri,
            can_submit_children=can_submit_children,
            priority_band=priority_band,
            intra_band_priority=intra_band_priority,
            checkpoint_grace_seconds=checkpoint_grace_seconds,
            estimated_duration_seconds=estimated_duration_seconds,
            named_assets=named_assets,
            dependencies=dependencies,
            tpu_chips=tpu_chips,
            setup=setup,
            reclaim_policy=reclaim_policy,
            cross_region_transfer_policy=cross_region_transfer_policy,
        ),
        accelerator_type=accelerator_type,
        atomic=atomic,
        capacity_class=capacity_class,
        execution=execution,
    )


def workload_list_params(*, org_id: str, project_id: str, state: WorkloadState | None) -> QueryParams:
    """Build workload-list query parameters without serializing empty state."""

    return {"org_id": org_id, "project_id": project_id, **({"state": state.value} if state else {})}


def capacity_list_params(
    *,
    org_id: str,
    project_id: str,
    accelerator_type: str | None = None,
    capacity_class: CapacityClass | None = None,
) -> QueryParams:
    """Build capacity-pool list query parameters without serializing unset filters."""

    params: QueryParams = {"org_id": org_id, "project_id": project_id}
    if accelerator_type is not None:
        params["accelerator_type"] = accelerator_type
    if capacity_class is not None:
        params["capacity_class"] = capacity_class.value
    return params


def managed_result_object_id(uri: str) -> str:
    """Validate one managed result URI and return its object identifier."""

    reference = parse_managed_uri(uri)
    if reference.kind is not ManagedArtifactKind.RESULTS:
        raise ValueError("authenticated managed reads currently support result artifacts")
    return reference.object_id


def stored_callable_artifact(artifact: CallableArtifact, uri: str) -> StoredCallableArtifact:
    """Construct the stored callable metadata returned after an artifact upload."""

    return StoredCallableArtifact(
        uri=uri,
        sha256=artifact.sha256,
        python=artifact.python,
        format_version=artifact.format_version,
        signature=artifact.signature,
    )


def cell_action_target(
    cell_id: str,
    action: tp.Literal["drain", "delete"],
    *,
    force: bool = False,
) -> tuple[str, str]:
    """Return the HTTP method and path for one cell administrative action."""

    if action == "drain":
        return "POST", f"/api/v1/cells/{cell_id}/drain"
    return "DELETE", f"/api/v1/cells/{cell_id}?force=true" if force else f"/api/v1/cells/{cell_id}"
