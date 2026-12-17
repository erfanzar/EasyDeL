# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""EC2 instance ownership tags, idempotency tokens, and RunInstances parameter mapping."""

from __future__ import annotations

import base64
import hashlib
import typing as tp

from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity.drivers.base import MutationContext
from eyvan.capacity.providers.aws.api import Ec2Instance

CELL_TAG = "eyvan:cell"
GENERATION_TAG = "eyvan:generation"
FENCE_TAG = "eyvan:fence"
LIVE_STATES = frozenset({"pending", "running", "stopping", "stopped", "shutting-down"})
TERMINAL_STATES = frozenset({"shutting-down", "terminated"})

_OPTIONAL_PARAMS = (
    ("subnet_id", "SubnetId"),
    ("zone", "Placement.AvailabilityZone"),
    ("iam_instance_profile", "IamInstanceProfile.Name"),
    ("key_name", "KeyName"),
)


def ownership_tags(cell_id: str, context: MutationContext) -> dict[str, str]:
    """Return the tags that identify an EC2 instance's owning cell incarnation."""

    return {
        CELL_TAG: cell_id,
        GENERATION_TAG: str(context.generation),
        FENCE_TAG: context.fencing_token,
    }


def client_token(cell_id: str, context: MutationContext) -> str:
    """Return the deterministic 48-char idempotency token for one cell launch."""

    material = f"{cell_id}\n{context.generation}\n{context.fencing_token}".encode()
    return hashlib.sha256(material).hexdigest()[:48]


def owns(instance: Ec2Instance, cell_id: str, context: MutationContext) -> bool:
    """Return whether ``instance`` belongs to this incarnation of ``cell_id``."""

    return (
        instance.tags.get(CELL_TAG) == cell_id
        and instance.tags.get(GENERATION_TAG) == str(context.generation)
        and instance.tags.get(FENCE_TAG) == context.fencing_token
    )


def is_live(instance: Ec2Instance) -> bool:
    """Return whether ``instance`` still holds hardware."""

    return instance.state in LIVE_STATES and instance.state not in TERMINAL_STATES


def launch_parameters(
    cell_id: str,
    desired: tp.Mapping[str, JsonValue],
    context: MutationContext,
) -> dict[str, str]:
    """Build ``RunInstances`` Query API parameters for one cell."""

    params: dict[str, str] = {
        "ImageId": str(desired["image_id"]),
        "InstanceType": str(desired["instance_type"]),
        "MinCount": "1",
        "MaxCount": "1",
        "ClientToken": client_token(cell_id, context),
    }
    for src_key, dst_key in _OPTIONAL_PARAMS:
        val = desired.get(src_key)
        if isinstance(val, str) and val:
            params[dst_key] = val
    groups = desired.get("security_group_ids")
    if isinstance(groups, list):
        for index, group in enumerate((item for item in groups if isinstance(item, str) and item), start=1):
            params[f"SecurityGroupId.{index}"] = group
    user_data = desired.get("user_data")
    if isinstance(user_data, str) and user_data:
        params["UserData"] = base64.b64encode(user_data.encode("utf-8")).decode("ascii")
    if str(desired.get("capacity_class") or "on_demand").replace("-", "_") == "spot":
        params["InstanceMarketOptions.MarketType"] = "spot"
        params["InstanceMarketOptions.SpotOptions.SpotInstanceType"] = "one-time"
        params["InstanceMarketOptions.SpotOptions.InstanceInterruptionBehavior"] = "terminate"
    params["TagSpecification.1.ResourceType"] = "instance"
    for index, (key, value) in enumerate(sorted(ownership_tags(cell_id, context).items()), start=1):
        params[f"TagSpecification.1.Tag.{index}.Key"] = key
        params[f"TagSpecification.1.Tag.{index}.Value"] = value
    return params


def observation_metadata(instance: Ec2Instance) -> JsonObject:
    """Return cell observation metadata derived from ``instance``."""

    return {
        "instance_id": instance.instance_id,
        "instance_state": instance.state,
        "instance_type": instance.instance_type,
        "availability_zone": instance.availability_zone,
        "private_ip": instance.private_ip,
        "public_ip": instance.public_ip,
    }


__all__ = (
    "CELL_TAG",
    "FENCE_TAG",
    "GENERATION_TAG",
    "LIVE_STATES",
    "TERMINAL_STATES",
    "client_token",
    "is_live",
    "launch_parameters",
    "observation_metadata",
    "ownership_tags",
    "owns",
)
