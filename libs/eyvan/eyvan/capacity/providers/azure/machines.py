# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Azure VM ownership tags, deterministic VM naming, and ARM request bodies."""

from __future__ import annotations

import base64
import re
import typing as tp

from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity.drivers.base import MutationContext
from eyvan.capacity.providers._common import short_sha256
from eyvan.capacity.providers.azure.api import AzureVirtualMachine

CELL_TAG = "eyvan-cell"
GENERATION_TAG = "eyvan-generation"
FENCE_TAG = "eyvan-fence"
LIVE_STATES = frozenset({"Creating", "Updating", "Succeeded", "Failed"})

_MAX_NAME = 64
_ILLEGAL = re.compile(r"[^A-Za-z0-9-]")


def vm_name(cell_id: str) -> str:
    """Return the deterministic ARM VM name for ``cell_id``."""

    cleaned = _ILLEGAL.sub("-", cell_id).strip("-") or "cell"
    if len(cleaned) <= _MAX_NAME:
        return cleaned
    return f"{cleaned[: _MAX_NAME - 13]}-{short_sha256(cell_id, 12)}"


def ownership_tags(cell_id: str, context: MutationContext) -> dict[str, str]:
    """Return the tags that identify a VM's owning cell incarnation."""

    return {
        CELL_TAG: cell_id,
        GENERATION_TAG: str(context.generation),
        FENCE_TAG: context.fencing_token,
    }


def owns(machine: AzureVirtualMachine, cell_id: str, context: MutationContext) -> bool:
    """Return whether ``machine`` belongs to this incarnation of ``cell_id``."""

    return (
        machine.tags.get(CELL_TAG) == cell_id
        and machine.tags.get(GENERATION_TAG) == str(context.generation)
        and machine.tags.get(FENCE_TAG) == context.fencing_token
    )


def is_live(machine: AzureVirtualMachine) -> bool:
    """Return whether ``machine`` still exists and bills."""

    return machine.provisioning_state in LIVE_STATES


def vm_body(
    cell_id: str,
    desired: tp.Mapping[str, JsonValue],
    context: MutationContext,
    *,
    location: str,
) -> JsonObject:
    """Build the ARM ``PUT .../virtualMachines/{name}`` request body."""

    image_id = desired.get("image_id")
    image_ref: JsonObject = (
        {"id": image_id}
        if isinstance(image_id, str) and image_id
        else {
            "publisher": str(desired.get("image_publisher") or "Canonical"),
            "offer": str(desired.get("image_offer") or "ubuntu-24_04-lts"),
            "sku": str(desired.get("image_sku") or "server"),
            "version": str(desired.get("image_version") or "latest"),
        }
    )
    properties: JsonObject = {
        "hardwareProfile": {"vmSize": str(desired["vm_size"])},
        "storageProfile": {
            "imageReference": image_ref,
            "osDisk": {"createOption": "FromImage", "deleteOption": "Delete"},
        },
        "osProfile": {
            "computerName": vm_name(cell_id),
            "adminUsername": str(desired.get("admin_username") or "eyvan"),
            "linuxConfiguration": {"disablePasswordAuthentication": True},
        },
        "networkProfile": {
            "networkInterfaces": [{"id": str(desired["network_interface_id"]), "properties": {"deleteOption": "Delete"}}]
        },
    }
    if str(desired.get("capacity_class") or "on_demand").replace("-", "_") == "spot":
        properties["priority"] = "Spot"
        properties["evictionPolicy"] = "Delete"
        properties["billingProfile"] = {"maxPrice": -1}
    user_data = desired.get("user_data")
    if isinstance(user_data, str) and user_data:
        properties["userData"] = base64.b64encode(user_data.encode("utf-8")).decode("ascii")
    body: JsonObject = {"location": location, "tags": ownership_tags(cell_id, context), "properties": properties}
    zone = desired.get("zone")
    if isinstance(zone, str) and zone:
        body["zones"] = [zone]
    return body


def observation_metadata(machine: AzureVirtualMachine) -> JsonObject:
    """Return cell observation metadata derived from ``machine``."""

    return {
        "vm_name": machine.name,
        "provisioning_state": machine.provisioning_state,
        "vm_size": machine.vm_size,
        "zone": machine.zone,
        "private_ip": machine.private_ip,
    }


__all__ = (
    "CELL_TAG",
    "FENCE_TAG",
    "GENERATION_TAG",
    "LIVE_STATES",
    "is_live",
    "observation_metadata",
    "ownership_tags",
    "owns",
    "vm_body",
    "vm_name",
)
