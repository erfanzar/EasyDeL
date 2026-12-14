# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Azure capacity: one virtual machine per cell, fenced by tags."""

from __future__ import annotations

from eyvan._internal.json_types import JsonObject
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers._common import TaggedInstanceCapacityDriver
from eyvan.capacity.drivers.base import CapacityProviderFailureCode, MutationContext
from eyvan.capacity.fleet_state import FleetCellRecord, FleetStateStore
from eyvan.capacity.providers.azure.api import AzureApi, AzureVirtualMachine, parse_nic_private_ip
from eyvan.capacity.providers.azure.machines import (
    CELL_TAG,
    FENCE_TAG,
    GENERATION_TAG,
    is_live,
    observation_metadata,
    vm_body,
    vm_name,
)

_READY_STATES = frozenset({"Succeeded"})
_PENDING_STATES = frozenset({"Creating", "Updating"})


class AzureVmCapacityDriver(TaggedInstanceCapacityDriver):
    """Provision one Azure virtual machine per Eyvan capacity cell."""

    provider_name = "azure-vm"
    _field_label = "azure"
    _resource_prefix = "azure"
    _instance_meta_key = "azure_vm_name"
    _disowned_detail = "Azure holds a VM tagged for this cell that its fencing token disowns"
    _delete_action = "delete its VM"
    _allowed_backends = frozenset({"azure", "azure-vm"})
    _required_fields = ("vm_size", "network_interface_id")

    def __init__(self, state: FleetStateStore | None = None, *, api: AzureApi | None = None, location: str = "") -> None:
        if api is None:  # pragma: no cover - constructed with an api in every test
            raise ValueError(
                "the Azure driver requires an ARM client; build one with "
                "HttpAzureApi(subscription_id=..., resource_group=..., location=..., token=...)"
            )
        super().__init__(state)
        self.api = api
        self.location = location or getattr(api, "location", "")

    def _region_from_document(self, document: JsonObject) -> str:
        return str(document.get("region") or self.location)

    def _current_vm(self, record: FleetCellRecord) -> AzureVirtualMachine | None:
        machine = self.api.get_vm(vm_name(record.name))
        if machine is None or not is_live(machine):
            return None
        return machine if self._tags_match_record(machine.tags, record, GENERATION_TAG, FENCE_TAG) else None

    _fetch_owned = _current_vm

    def _cell_vms(self, cell_id: str) -> list[AzureVirtualMachine]:
        return [m for m in self.api.list_vms() if m.tags.get(CELL_TAG) == cell_id and is_live(m)]

    def _disowned(self, record: FleetCellRecord) -> list[AzureVirtualMachine]:
        return [
            m
            for m in self._cell_vms(record.name)
            if not self._tags_match_record(m.tags, record, GENERATION_TAG, FENCE_TAG)
        ]

    def _has_disowned(self, record: FleetCellRecord) -> bool:
        return bool(self._disowned(record))

    def _resolved_private_ip(self, machine: AzureVirtualMachine) -> str | None:
        if machine.private_ip:
            return machine.private_ip
        if callable(get_nic := getattr(self.api, "get_network_interface", None)):
            return next((ip for nic_id in machine.nic_ids if (ip := parse_nic_private_ip(get_nic(nic_id)))), None)
        return None

    def _launch_instance(self, cell_id: str, document: JsonObject, context: MutationContext) -> AzureVirtualMachine:
        return self.api.create_or_update_vm(
            vm_name(cell_id),
            vm_body(cell_id, document, context, location=self._region_from_document(document)),
        )

    def _terminate_cell_instances(self, cell_id: str) -> None:
        for machine in self._cell_vms(cell_id):
            self.api.delete_vm(machine.name)

    def _instance_id(self, instance: AzureVirtualMachine) -> str:
        return instance.name

    def _instance_state_and_endpoint(
        self, instance: AzureVirtualMachine, fallback_endpoint: str | None
    ) -> tuple[CapacityStatus | None, str | None, JsonObject, CapacityProviderFailureCode | None]:
        extra = observation_metadata(instance)
        if instance.eviction_reason:
            extra["preemption_reason"] = instance.eviction_reason
        if instance.provisioning_state in _READY_STATES:
            return CapacityStatus.HEALTHY, fallback_endpoint or self._resolved_private_ip(instance), extra, None
        state = CapacityStatus.WAITING if instance.provisioning_state in _PENDING_STATES else None
        return state, fallback_endpoint, extra, None


__all__ = ("AzureVmCapacityDriver",)
