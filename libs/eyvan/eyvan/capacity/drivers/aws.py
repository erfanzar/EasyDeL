# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""EC2 capacity: one instance per cell, fenced by tags."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace

from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers._common import TaggedInstanceCapacityDriver, assert_owns_record, status_observation
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    CellObservation,
    MutationContext,
    StaleMutationError,
)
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
_LAUNCH_OWNER = "aws_launch_owner"
_LAUNCH_IDS = "aws_launch_instance_ids"
_RELEASE_PENDING = "aws_release_pending"
_PENDING_IDS = "aws_pending_termination_ids"


@dataclass(frozen=True, slots=True, kw_only=True)
class _ApplyContext(MutationContext):
    """Keep the exact RunInstances request in memory; persist only its digest."""

    params: Mapping[str, str] = field(repr=False, compare=False)
    request_sha256: str
    region: str

    def check_request(self, record: FleetCellRecord, visible: Ec2Instance | None = None) -> None:
        owner = record.metadata.get(_LAUNCH_OWNER)
        if is_json_object(owner) and ("request_sha256" in owner or "adoption_sha256" in owner):
            matches = owner.get("request_sha256", owner.get("adoption_sha256")) == self.request_sha256
        else:
            # Legacy records cannot prove the whole request. At least reject
            # conflicts with the placement and hardware we can already verify.
            zone = self.params.get("Placement.AvailabilityZone")
            matches = (
                record.zone in (None, zone)
                and record.metadata.get("region") in (None, self.region)
                and (visible is None or visible.instance_type in (None, self.params["InstanceType"]))
                and (visible is None or zone is None or visible.availability_zone in (None, zone))
            )
        if not matches:
            raise CapacityProviderError(
                f"cannot change EC2 launch parameters for {record.name!r} without a new fence",
                code=CapacityProviderFailureCode.CONFIGURATION,
            )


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
        self._discovery: ContextVar[MutationContext | None] = ContextVar("ec2_discovery", default=None)

    @contextmanager
    def _discovery_fence(self, context: MutationContext) -> Iterator[None]:
        # The shared lifecycle passes only the record to the discovery hook.
        token = self._discovery.set(context)
        try:
            yield
        finally:
            self._discovery.reset(token)

    def _cell_instances(self, record: FleetCellRecord) -> list[Ec2Instance]:
        instances = self.api.describe_instances({f"tag:{CELL_TAG}": record.name})
        unresolved = [i for i in instances if i.state != "terminated"]
        if unresolved and (_LAUNCH_OWNER in record.metadata or record.fencing_token):
            # Persist every page before spot lookup or another describe can fail
            # or hide an instance, even when a lifecycle commit would follow.
            self._remember_observation(record, unresolved)
        return [i for i in instances if is_live(i)]

    def _disowned_instances(self, record: FleetCellRecord) -> list[Ec2Instance]:
        return [
            i
            for i in self._cell_instances(record)
            if not self._tags_match_record(i.tags, record, GENERATION_TAG, FENCE_TAG)
        ]

    def _has_disowned(self, record: FleetCellRecord) -> bool:
        return bool(self._disowned_instances(record))

    def _current_instance(self, record: FleetCellRecord) -> Ec2Instance | None:
        owned = [
            i for i in self._cell_instances(record) if self._tags_match_record(i.tags, record, GENERATION_TAG, FENCE_TAG)
        ]
        if not owned:
            return None
        remembered = record.metadata.get(_INSTANCE_KEY)
        chosen = next((i for i in owned if i.instance_id == remembered), owned[0])
        if isinstance(context := self._discovery.get(), _ApplyContext):
            context.check_request(record, chosen)
        ask = getattr(self.api, "describe_spot_instance_requests", None)
        statuses = ask([chosen.instance_id]) if callable(ask) else None
        code = statuses.get(chosen.instance_id) if isinstance(statuses, dict) else None
        return (
            replace(chosen, spot_interruption=code)
            if isinstance(code, str) and code.startswith("marked-for-")
            else chosen
        )

    _fetch_owned = _current_instance

    @staticmethod
    def _record_owner(record: FleetCellRecord) -> JsonValue:
        # A pending release has already advanced the live fence. Never use
        # that cleanup identity as a fallback for missing RunInstances tags.
        if record.metadata.get(_RELEASE_PENDING):
            return record.metadata.get(_LAUNCH_OWNER)
        # Older records may have only the selected ID and the cell fence.
        return record.metadata.get(
            _LAUNCH_OWNER, {"generation": record.generation, "fencing_token": record.fencing_token}
        )

    @staticmethod
    def _launch_context(cell_id: str, owner: object, context: MutationContext | None = None) -> MutationContext:
        if not is_json_object(owner):
            raise StaleMutationError(f"missing EC2 launch ownership for {cell_id!r}")
        generation, token = owner.get("generation"), owner.get("fencing_token")
        if type(generation) is not int or not isinstance(token, str) or not token:
            raise StaleMutationError(f"invalid EC2 launch ownership for {cell_id!r}")
        if context is None:
            return MutationContext(idempotency_key="observe", generation=generation, fencing_token=token)
        return replace(context, generation=generation, fencing_token=token)

    @staticmethod
    def _remember_ids(record: FleetCellRecord, seen: list[str]) -> None:
        ids = record.metadata.setdefault(_LAUNCH_IDS, [])
        if not isinstance(ids, list):
            raise StaleMutationError(f"invalid EC2 launch IDs for {record.name!r}")
        pending = record.metadata.get(_PENDING_IDS)
        for iid in seen:
            if iid not in ids:
                ids.append(iid)
                # Cleanup may already have retired other launch IDs. Only
                # extend its outstanding set with newly discovered ones.
                if isinstance(pending, list) and iid not in pending:
                    pending.append(iid)

    def _remember_observation(self, record: FleetCellRecord, instances: list[Ec2Instance]) -> None:
        owner = self._record_owner(record)
        launch = self._launch_context(record.name, owner)
        known = record.metadata.get(_LAUNCH_IDS, [])
        seen = [i.instance_id for i in instances if owns(i, record.name, launch)]
        if not seen or (isinstance(known, list) and all(iid in known for iid in seen)):
            return

        context = self._discovery.get()

        def remember(cur: FleetCellRecord) -> None:
            if context is not None:
                self._accept_mutation(cur, context)
            same_fence = (cur.generation, cur.fencing_token) == (record.generation, record.fencing_token)
            if not same_fence or self._record_owner(cur) != owner:
                raise StaleMutationError(f"cell {record.name!r} changed ownership during observation")
            cur.metadata.setdefault(_LAUNCH_OWNER, owner)
            previous = cur.metadata.get(_INSTANCE_KEY)
            self._remember_ids(cur, [previous, *seen] if isinstance(previous, str) else seen)

        with self._exclusive_lease(record.name, "observe"):
            if context is not None:
                updated = self._mutate_locked(record.name, remember, context)
                if updated is None:
                    raise StaleMutationError(f"cell {record.name!r} disappeared during discovery")
            else:
                # A pending release already has a drain tombstone at this generation.
                # Check the live record's exact fence in the atomic mutation instead.
                updated = self.state.mutate_record(record.name, remember)
            record.metadata[_LAUNCH_IDS] = updated.metadata[_LAUNCH_IDS]

    def _cleanup_launch(
        self,
        cell_id: str,
        launch: MutationContext,
        context: MutationContext,
        metadata: JsonObject,
        *,
        replay: bool = False,
    ) -> None:
        # A filtered describe can omit any subset of the instances, even immediately
        # after a successful TerminateInstances. Persist outstanding IDs *before*
        # sending the RPC; only a tagged `terminated` observation retires an ID.
        remembered = metadata.get(_INSTANCE_KEY)
        known = metadata.get(_LAUNCH_IDS, [remembered] if remembered else [])
        saved = metadata.get(_PENDING_IDS, known)
        if not isinstance(saved, list):
            raise StaleMutationError(f"invalid EC2 termination ownership for {cell_id!r}")
        pending: set[str] = set()
        for iid in saved:
            if not isinstance(iid, str) or not iid:
                raise StaleMutationError(f"invalid EC2 termination ID for {cell_id!r}")
            pending.add(iid)

        # A lost launch reply leaves no ID. Unlike a completed tombstone replay,
        # it still needs positive evidence even if DescribeInstances finds nothing.
        needs_match = not replay and _LAUNCH_OWNER in metadata
        for can_terminate in (True, False):
            live: list[str] = []
            for instance in self.api.describe_instances({f"tag:{CELL_TAG}": cell_id}):
                if not owns(instance, cell_id, launch):
                    continue
                needs_match = False
                if instance.state == "terminated":
                    pending.discard(instance.instance_id)
                else:
                    pending.add(instance.instance_id)
                    if is_live(instance):
                        live.append(instance.instance_id)
            self.state.require_lease()
            ids = sorted(pending)
            if pending and metadata.get(_PENDING_IDS) != ids:
                # The release fence may already be a drain tombstone. Under this
                # lease update only cleanup progress, never the launch fence.
                if replay:
                    self._tombstone_locked(
                        cell_id, context, metadata={_LAUNCH_OWNER: metadata[_LAUNCH_OWNER], _PENDING_IDS: [*ids]}
                    )
                else:
                    self.state.mutate_record(cell_id, lambda cur, ids=ids: cur.metadata.update({_PENDING_IDS: [*ids]}))
                metadata[_PENDING_IDS] = [*ids]
            if not can_terminate or not live:
                break
            self.state.require_lease()
            self.api.terminate_instances(live)
        if pending or needs_match:
            raise CapacityProviderError(
                f"EC2 termination for {cell_id!r} is not yet confirmed; retry cleanup before replacing or releasing it",
                code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
            )

    def _fenced_mutate_or_create(
        self, cell_id: str, mutate: Callable[[FleetCellRecord], None], context: MutationContext
    ) -> FleetCellRecord:
        # The shared apply path stamps the new fence before looking up an instance.
        # Retire its predecessor under the same lease, before that stamp can hide it.
        with self._exclusive_lease(cell_id, "apply"):
            record = self.state.get(cell_id)
            if record is None and (self.state.cell_tombstone(cell_id) or {}).get(_PENDING_IDS):
                raise CapacityProviderError(
                    f"EC2 release for {cell_id!r} is still pending",
                    code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                )
            if record is None or (_LAUNCH_OWNER not in record.metadata and _INSTANCE_KEY not in record.metadata):
                return self._mutate_or_create_locked(cell_id, mutate, context)
            accepted = self._accept_mutation(record, context)
            if record.desired_state == "down" and context.generation == record.generation:
                raise StaleMutationError(f"cannot apply at the drain fence for cell {cell_id!r}")
            if record.metadata.get(_RELEASE_PENDING):
                raise CapacityProviderError(
                    f"EC2 release for {cell_id!r} is still pending",
                    code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                )
            launch = self._launch_context(cell_id, self._record_owner(record), context)
            if launch == context:
                if record.metadata.get(_PENDING_IDS):
                    raise CapacityProviderError(
                        f"EC2 replacement for {cell_id!r} is pending",
                        code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                    )
                # The shared path skips _launch_instance for a visible instance.
                # Check even exact-key replays here, before stamping a new key.
                if isinstance(context, _ApplyContext):
                    context.check_request(record)
                if not accepted:
                    return record
                return self._mutate_or_create_locked(cell_id, lambda cur: self._stamp(cur, context), context)
            if not accepted:
                raise StaleMutationError(f"cannot reuse an earlier apply key to replace cell {cell_id!r}")
            self._cleanup_launch(cell_id, launch, context, record.metadata)

            def replace_claim(cur: FleetCellRecord) -> None:
                mutate(cur)
                cur.metadata.pop(_LAUNCH_OWNER, None)
                cur.metadata.pop(_LAUNCH_IDS, None)
                cur.metadata.pop(_PENDING_IDS, None)
                cur.metadata.pop(_INSTANCE_KEY, None)
                cur.execution_endpoint = None
                cur.state = CapacityStatus.WAITING

            return self._mutate_or_create_locked(cell_id, replace_claim, context)

    def _fenced_mutate(
        self, cell_id: str, mutate: Callable[[FleetCellRecord], None], context: MutationContext
    ) -> FleetCellRecord | None:
        # The shared reconcile path clears or replaces its current instance ID
        # on a partial describe. Keep cleanup evidence in the same atomic write.
        def remember_ids(record: FleetCellRecord) -> None:
            self._accept_mutation(record, context)
            previous = record.metadata.get(_INSTANCE_KEY)
            fallback = self._record_owner(record)
            mutate(record)
            current = record.metadata.get(_INSTANCE_KEY)
            # A concurrent same-fence launch could have won since the claim.
            if isinstance(context, _ApplyContext):
                context.check_request(record)
            seen = [iid for iid in (previous, current) if isinstance(iid, str)]
            if not seen:
                return
            owner = record.metadata.setdefault(_LAUNCH_OWNER, fallback)
            if isinstance(context, _ApplyContext) and is_json_object(owner) and "request_sha256" not in owner:
                # Bind visible retries without granting permission to replay
                # RunInstances if the adopted instance disappears.
                owner.setdefault("adoption_sha256", context.request_sha256)
            self._remember_ids(record, seen)

        return super()._fenced_mutate(cell_id, remember_ids, context)

    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._discovery_fence(context):
            return super().reconcile(cell_id, context)

    def apply_capacity(
        self, cell_id: str, desired: Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        # ClientToken is zonal when a zone or subnet is supplied. Bind retries
        # to the exact request without persisting UserData or other parameters.
        document = self._validate_desired(desired)
        params = launch_parameters(cell_id, document, context)
        request = json.dumps([document["region"], getattr(self.api, "region", None), params], sort_keys=True)
        apply = _ApplyContext(
            idempotency_key=context.idempotency_key,
            generation=context.generation,
            fencing_token=context.fencing_token,
            correlation_id=context.correlation_id,
            params=params,
            request_sha256=hashlib.sha256(request.encode()).hexdigest(),
            region=str(document["region"]),
        )
        with self._discovery_fence(apply):
            return super().apply_capacity(cell_id, desired, apply)

    def _launch_instance(self, cell_id: str, document: JsonObject, context: MutationContext) -> Ec2Instance:
        # Drain/release advance the cell fence, not the tags of RunInstances.
        # Save those tags before a transport timeout can lose the instance id.
        if not isinstance(context, _ApplyContext):
            raise StaleMutationError(f"missing EC2 launch request for {cell_id!r}")
        owner: JsonObject = {
            "generation": context.generation,
            "fencing_token": context.fencing_token,
            "request_sha256": context.request_sha256,
        }

        def remember(record: FleetCellRecord) -> None:
            if record.metadata.get(_PENDING_IDS):
                raise CapacityProviderError(
                    f"EC2 replacement for {cell_id!r} is pending",
                    code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                )
            if record.desired_state != "up" or (record.generation, record.fencing_token) != (
                context.generation,
                context.fencing_token,
            ):
                raise StaleMutationError(f"cell {cell_id!r} is no longer acquiring capacity")
            previous = record.metadata.get(_LAUNCH_OWNER)
            if previous is not None or _INSTANCE_KEY in record.metadata:
                if not is_json_object(previous) or "request_sha256" not in previous:
                    raise CapacityProviderError(
                        f"cannot replay an adopted EC2 launch for {cell_id!r} without a new fence",
                        code=CapacityProviderFailureCode.CONFIGURATION,
                    )
                record.metadata[_LAUNCH_OWNER] = {**previous, "retried": True}
            else:
                record.metadata[_LAUNCH_OWNER] = owner

        if self._fenced_mutate(cell_id, remember, context) is None:
            raise StaleMutationError(f"cell {cell_id!r} disappeared before launch")
        try:
            launched = self.api.run_instances(context.params)
        except CapacityProviderError as exc:
            # A refusal on a retry cannot disprove an earlier lost reply.
            if exc.code in {CapacityProviderFailureCode.CONFIGURATION, CapacityProviderFailureCode.STOCKOUT}:

                def forget_refusal(record: FleetCellRecord) -> None:
                    if record.metadata.get(_LAUNCH_OWNER) == owner:
                        record.metadata.pop(_LAUNCH_OWNER)

                self._fenced_mutate(cell_id, forget_refusal, context)
            raise
        if (existing := next((i for i in launched if owns(i, cell_id, context)), None)) is None:
            raise CapacityProviderError(
                f"EC2 accepted the launch for {cell_id!r} but returned no instance carrying its ownership tags; "
                "the next reconcile will look for one rather than launching a second",
                code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
            )
        current = self.state.get(cell_id)
        if (
            current is None
            or current.desired_state != "up"
            or not self._tags_match_record(existing.tags, current, GENERATION_TAG, FENCE_TAG)
        ):
            self.api.terminate_instances([existing.instance_id])
            raise StaleMutationError(f"cell {cell_id!r} changed ownership during launch")
        return existing

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        def drain_record(record: FleetCellRecord) -> None:
            if record.metadata.get(_RELEASE_PENDING):
                raise StaleMutationError(f"cannot drain a pending EC2 release for {cell_id!r}")
            if _INSTANCE_KEY in record.metadata and _LAUNCH_OWNER not in record.metadata:
                record.metadata[_LAUNCH_OWNER] = self._record_owner(record)
            record.desired_state = "down"
            record.state = CapacityStatus.DRAINING
            self._stamp(record, context)

        with self._exclusive_lease(cell_id, "drain"):
            # Even a settled release needs its original owner for late discovery.
            # drain_record replaces the whole tombstone when the cell is absent.
            if self.state.get(cell_id) is None and _LAUNCH_OWNER in (self.state.cell_tombstone(cell_id) or {}):
                raise StaleMutationError(f"cannot drain a released EC2 cell {cell_id!r}")
            record = self.state.drain_record(cell_id, context.generation, context.fencing_token, drain_record)
        if record is None:
            return status_observation(cell_id, CapacityStatus.DRAINING, context.generation)
        return self._observation(record, self._fetch_owned(record))

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._exclusive_lease(cell_id, "release"):
            record = self.state.get(cell_id)
            if record is None:
                tomb = self.state.cell_tombstone(cell_id)
                if tomb is None or _LAUNCH_OWNER not in tomb:
                    return self._tombstone_locked(cell_id, context)
                owner = self._validate_tombstone_replay(
                    cell_id,
                    context,
                    tomb,
                    cleanup_key=_LAUNCH_OWNER,
                    on_malformed=lambda field: StaleMutationError(f"invalid EC2 release {field}"),
                )
                metadata = tomb
            else:
                assert_owns_record(record, cell_id, context, action=self._delete_action)
                metadata = record.metadata
                owner = self._record_owner(record)
            launch = self._launch_context(cell_id, owner, context)
            if record is not None and (not metadata.get(_RELEASE_PENDING) or context.generation > record.generation):
                if metadata.get(_RELEASE_PENDING) and context.idempotency_key in record.idempotency_keys:
                    raise StaleMutationError(f"cannot reuse an earlier key to take over EC2 release for {cell_id!r}")

                # Legacy records use the live fence as their launch identity.
                # Save it atomically with the release fence before any RPC.
                def begin_release(cur: FleetCellRecord) -> None:
                    cur.desired_state = "down"
                    cur.state = CapacityStatus.DRAINING
                    cur.metadata.setdefault(_LAUNCH_OWNER, owner)
                    cur.metadata[_RELEASE_PENDING] = True
                    self._stamp(cur, context)

                self.state.drain_record(cell_id, context.generation, context.fencing_token, begin_release)
            self._cleanup_launch(cell_id, launch, context, metadata, replay=record is None)
            if record is None and _PENDING_IDS not in metadata:
                return status_observation(cell_id, CapacityStatus.RELEASED, context.generation)
            return self._tombstone_locked(cell_id, context, metadata={_LAUNCH_OWNER: owner})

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
