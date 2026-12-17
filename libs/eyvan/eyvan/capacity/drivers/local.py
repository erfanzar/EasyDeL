# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fenced single-host capacity driver for Eyvan development agents."""

from __future__ import annotations

import typing as tp
from datetime import datetime

from eyvan._internal.compat import UTC
from eyvan._internal.json_types import JsonValue
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers._common import FencedCapacityDriverBase, absent_observation, status_observation
from eyvan.capacity.drivers.base import CellCapabilities, CellObservation, MutationContext
from eyvan.capacity.fleet_state import FleetCellRecord


class LocalCapacityDriver(FencedCapacityDriverBase):
    """Materialize a logical cell on the local agent host for development only."""

    provider_name = "local"
    execution_backend = "native-local"
    accelerator_types = ("cpu", "gpu", "tpu")
    capacity_classes = ("on-demand", "spot", "reserved")

    def capabilities(self) -> CellCapabilities:
        return CellCapabilities(
            provider=self.provider_name,
            executor=self.execution_backend,
            accelerator_types=self.accelerator_types,
            capacity_classes=self.capacity_classes,
            capacity_backends=("local",),
            supports_callables=True,
            max_gang_replicas=1,
            supports_exec=False,
            resource_enforcement="none",
        )

    def observe(self, cell_id: str) -> CellObservation:
        record = self.state.get(cell_id)
        return absent_observation(cell_id) if record is None else self._observation(record)

    @classmethod
    def _observation(cls, record: FleetCellRecord) -> CellObservation:
        return CellObservation(
            cell_id=record.name,
            state=record.state,
            generation=record.generation,
            execution_endpoint=record.execution_endpoint,
            observed_at=datetime.now(UTC),
            runtime_process_count=1,
            metadata={
                "provider": cls.provider_name,
                "capacity_backend": cls.provider_name,
                "resource_id": f"local:{record.name}",
                "desired_state": record.desired_state,
                "provider_generation": record.provider_generation,
                **record.metadata,
            },
        )

    def _validate_desired(self, desired: tp.Mapping[str, JsonValue]) -> tuple[str, str, str, str | None]:
        cap_class = self._validate_contract(desired)
        return (
            self._required_string(desired, "accelerator_type"),
            cap_class,
            self._required_string(desired, "region"),
            self._optional_string(desired, "zone"),
        )

    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        accelerator_type, capacity_class, region, zone = self._validate_desired(desired)
        project = self._optional_string(desired, "project")
        agent_endpoint = self._optional_string(desired, "agent_endpoint")

        def mutate(record: FleetCellRecord) -> None:
            if not self._accept_mutation(record, context):
                return
            record.project = project
            record.zone = zone
            record.accelerator_type = accelerator_type
            record.capacity_class = capacity_class
            record.desired_state = "up"
            record.state = CapacityStatus.HEALTHY
            record.execution_endpoint = "local"
            record.provider_generation = max(record.provider_generation, 1)
            record.metadata.update({"capacity_backend": self.provider_name, "region": region})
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
            record.execution_endpoint = "local"
            self._stamp(record, context)

        record = self._fenced_mutate(cell_id, mutate, context)
        return self.observe(cell_id) if record is None else self._observation(record)

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        record = self._fenced_drain(cell_id, context)
        return (
            status_observation(cell_id, CapacityStatus.DRAINING, context.generation)
            if record is None
            else self._observation(record)
        )

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        return self._fenced_tombstone(cell_id, context, release_label="local release")


__all__ = ("LocalCapacityDriver",)
