# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fixed-host capacity for machines Eyvan does not provision."""

from __future__ import annotations

import typing as tp
from datetime import datetime

from eyvan._internal.compat import UTC
from eyvan._internal.identifiers import stable_id
from eyvan._internal.json_types import JsonValue
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers._common import (
    FencedCapacityDriverBase,
    absent_observation,
    attach_accelerator_metadata,
    status_observation,
)
from eyvan.capacity.drivers.base import CellCapabilities, CellObservation, MutationContext
from eyvan.capacity.fleet_state import FleetCellRecord, FleetStateStore

_MAX_MANUAL_HOSTS = 512


class ManualCapacityDriver(FencedCapacityDriverBase):
    """Adopt operator-declared hosts as one Eyvan capacity cell."""

    provider_name = "manual"
    execution_backend = "eyvan-native"
    accelerator_types = ("cpu", "gpu", "tpu")
    capacity_classes = ("on-demand", "reserved")

    def __init__(self, state: FleetStateStore | None = None, *, native_worker_port: int = 8100):
        super().__init__(state)
        self.native_worker_port = native_worker_port

    def capabilities(self) -> CellCapabilities:
        return CellCapabilities(
            provider=self.provider_name,
            executor=self.execution_backend,
            accelerator_types=self.accelerator_types,
            capacity_classes=self.capacity_classes,
            capacity_backends=("manual",),
            supports_callables=True,
            supports_checkpoint=True,
            supports_exec=True,
            resource_enforcement="backend",
        )

    def observe(self, cell_id: str) -> CellObservation:
        record = self.state.get(cell_id)
        return absent_observation(cell_id) if record is None else self._observation(record)

    def _observation(self, record: FleetCellRecord) -> CellObservation:
        endpoints = record.metadata.get("native_worker_endpoints")
        hosts = tuple(endpoints) if isinstance(endpoints, list) else ()
        metadata = self._base_metadata(record)
        attach_accelerator_metadata(metadata, record.accelerator_type)
        return CellObservation(
            cell_id=record.name,
            state=record.state,
            generation=record.generation,
            execution_endpoint=hosts[0] if len(hosts) == 1 else record.execution_endpoint,
            observed_at=datetime.now(UTC),
            runtime_process_count=len(hosts) if hosts else 1,
            metadata=metadata,
        )

    def _hosts(self, desired: tp.Mapping[str, JsonValue]) -> tuple[str, ...]:
        raw = desired.get("hosts", self._nested_options(desired).get("hosts"))
        if not isinstance(raw, list) or not raw:
            raise ValueError("manual capacity requires a non-empty 'hosts' list of native worker endpoints")
        if len(raw) > _MAX_MANUAL_HOSTS:
            raise ValueError(f"manual capacity supports at most {_MAX_MANUAL_HOSTS} hosts per cell")
        hosts: list[str] = []
        for entry in raw:
            if not isinstance(entry, str) or not (host := entry.strip()):
                raise ValueError("every manual capacity host must be a non-empty string")
            if not host.startswith(("http://", "https://")):
                raise ValueError(f"manual capacity host {host!r} must be an http(s) native worker endpoint")
            hosts.append(host)
        if len(set(hosts)) != len(hosts):
            raise ValueError("manual capacity hosts must not contain duplicates")
        return tuple(hosts)

    def _validate_desired(
        self, desired: tp.Mapping[str, JsonValue]
    ) -> tuple[str, str, str, str | None, tuple[str, ...]]:
        cap_class = self._validate_contract(
            desired,
            class_hint=". Operator-owned hosts are never provider-preemptible, so spot is not offered.",
        )
        return (
            self._required_string(desired, "accelerator_type"),
            cap_class,
            self._required_string(desired, "region"),
            self._optional_string(desired, "zone"),
            self._hosts(desired),
        )

    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        accelerator_type, capacity_class, region, zone, hosts = self._validate_desired(desired)
        agent_endpoint = self._optional_string(desired, "agent_endpoint")

        def mutate(record: FleetCellRecord) -> None:
            if not self._accept_mutation(record, context):
                return
            record.zone = zone
            record.accelerator_type = accelerator_type
            record.capacity_class = capacity_class
            record.desired_state = "up"
            record.state = CapacityStatus.HEALTHY
            record.execution_endpoint = hosts[0]
            record.provider_generation = max(record.provider_generation, 1)
            record.metadata.update(
                {
                    "capacity_backend": self.provider_name,
                    "region": region,
                    "native_worker_endpoints": list(hosts),
                    "management_uid": stable_id("manual", cell_id),
                }
            )
            if agent_endpoint is None:
                record.metadata.pop("agent_endpoint", None)
            else:
                record.metadata["agent_endpoint"] = agent_endpoint
            self._stamp(record, context)

        return self._observation(self._fenced_mutate_or_create(cell_id, mutate, context))

    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation:
        def mutate(record: FleetCellRecord) -> None:
            if not self._accept_mutation(record, context):
                return
            record.desired_state = "up"
            record.state = CapacityStatus.HEALTHY
            self._stamp(record, context)

        record = self._fenced_mutate(cell_id, mutate, context)
        return self.observe(cell_id) if record is None else self._observation(record)

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        record = self._fenced_drain(cell_id, context, check_accept=True)
        return (
            status_observation(cell_id, CapacityStatus.DRAINING, context.generation)
            if record is None
            else self._observation(record)
        )

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        return self._fenced_tombstone(cell_id, context, release_label="manual release")


__all__ = ("ManualCapacityDriver",)
