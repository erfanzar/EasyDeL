# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""EC2 capacity: one instance per cell, fenced by tags."""

from __future__ import annotations

from dataclasses import replace

from eyvan._internal.json_types import JsonObject
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers._common import TaggedInstanceCapacityDriver
from eyvan.capacity.drivers.base import CapacityProviderError, CapacityProviderFailureCode, MutationContext
from eyvan.capacity.fleet_state import FleetCellRecord, FleetStateStore
from eyvan.capacity.providers.aws.api import Ec2Api, Ec2Instance
from eyvan.capacity.providers.aws.instances import (
    CELL_TAG,
    FENCE_TAG,
    GENERATION_TAG,
    client_token,
    is_live,
    launch_parameters,
    observation_metadata,
    owns,
)

_INSTANCE_KEY = "aws_instance_id"


class AwsEc2CapacityDriver(TaggedInstanceCapacityDriver):
    """Provision one EC2 instance per Eyvan capacity cell."""

    provider_name = "aws-ec2"
    _field_label = "aws"
    _resource_prefix = "aws"
    _instance_meta_key = _INSTANCE_KEY
    _disowned_detail = "EC2 holds instances tagged for this cell that its fencing token disowns"
    _delete_action = "terminate its instances"
    _allowed_backends = frozenset({"aws", "aws-ec2", "ec2"})
    _required_fields = ("image_id", "instance_type", "region")

    def __init__(self, state: FleetStateStore | None = None, *, api: Ec2Api | None = None) -> None:
        if api is None:  # pragma: no cover - constructed with an api in every test
            raise ValueError(
                "the AWS driver requires an EC2 API client; build one with HttpEc2Api(region=..., credentials=...)"
            )
        super().__init__(state)
        self.api = api

    def _cell_instances(self, cell_id: str) -> list[Ec2Instance]:
        return [i for i in self.api.describe_instances({f"tag:{CELL_TAG}": cell_id}) if is_live(i)]

    def _disowned_instances(self, record: FleetCellRecord) -> list[Ec2Instance]:
        return [
            i
            for i in self._cell_instances(record.name)
            if not self._tags_match_record(i.tags, record, GENERATION_TAG, FENCE_TAG)
        ]

    def _has_disowned(self, record: FleetCellRecord) -> bool:
        return bool(self._disowned_instances(record))

    def _current_instance(self, record: FleetCellRecord) -> Ec2Instance | None:
        owned = [
            i
            for i in self._cell_instances(record.name)
            if self._tags_match_record(i.tags, record, GENERATION_TAG, FENCE_TAG)
        ]
        if not owned:
            return None
        remembered = record.metadata.get(_INSTANCE_KEY)
        chosen = next((i for i in owned if i.instance_id == remembered), owned[0])
        ask = getattr(self.api, "describe_spot_instance_requests", None)
        statuses = ask([chosen.instance_id]) if callable(ask) else None
        code = statuses.get(chosen.instance_id) if isinstance(statuses, dict) else None
        return (
            replace(chosen, spot_interruption=code)
            if isinstance(code, str) and code.startswith("marked-for-")
            else chosen
        )

    _fetch_owned = _current_instance

    def _launch_instance(self, cell_id: str, document: JsonObject, context: MutationContext) -> Ec2Instance:
        launched = self.api.run_instances(launch_parameters(cell_id, document, context))
        if (existing := next((i for i in launched if owns(i, cell_id, context)), None)) is None:
            raise CapacityProviderError(
                f"EC2 accepted the launch for {cell_id!r} but returned no instance carrying its ownership tags; "
                "the next reconcile will look for one rather than launching a second",
                code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
            )
        return existing

    def _terminate_cell_instances(self, cell_id: str) -> None:
        for instance in self._cell_instances(cell_id):
            self.api.terminate_instances([instance.instance_id])

    def _instance_id(self, instance: Ec2Instance) -> str:
        return instance.instance_id

    def _instance_state_and_endpoint(
        self, instance: Ec2Instance, fallback_endpoint: str | None
    ) -> tuple[CapacityStatus | None, str | None, JsonObject, CapacityProviderFailureCode | None]:
        extra = observation_metadata(instance)
        fc = CapacityProviderFailureCode.PREEMPTED if instance.spot_interruption else None
        if instance.spot_interruption:
            extra["preemption_reason"] = instance.spot_interruption
        if instance.state == "running":
            return CapacityStatus.HEALTHY, fallback_endpoint or instance.private_ip, extra, fc
        return (CapacityStatus.WAITING if instance.state == "pending" else None), fallback_endpoint, extra, fc

    def _client_token(self, cell_id: str, context: MutationContext) -> str:
        return client_token(cell_id, context)


__all__ = ("AwsEc2CapacityDriver",)
