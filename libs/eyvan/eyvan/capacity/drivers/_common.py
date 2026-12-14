# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared fencing, mutation, validation, and observation primitives for capacity drivers."""

from __future__ import annotations

import typing as tp
from contextlib import contextmanager
from datetime import datetime
from threading import RLock

from eyvan._internal.compat import UTC
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers.base import (
    CELL_ACCELERATOR_METADATA_KEY,
    CapacityProviderFailureCode,
    CellCapabilities,
    CellObservation,
    MutationContext,
    StaleMutationError,
    describe_cell_accelerator,
)
from eyvan.capacity.fleet_state import (
    FleetCellNotRegisteredError,
    FleetCellRecord,
    FleetStateStore,
    StaleFenceError,
)


def is_positive_int(value: object) -> tp.TypeGuard[int]:
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def is_valid_port(value: object) -> tp.TypeGuard[int]:
    return not isinstance(value, bool) and isinstance(value, int) and 1 <= value <= 65535


def accept_mutation(record: FleetCellRecord, context: MutationContext) -> bool:
    """Validate fencing ownership and return ``True`` when the key has not been applied."""

    if context.generation < record.generation:
        raise StaleMutationError(
            f"generation {context.generation} is older than cell {record.name!r} generation {record.generation}"
        )
    if (
        context.generation == record.generation
        and record.fencing_token is not None
        and record.fencing_token != context.fencing_token
    ):
        raise StaleMutationError(f"fencing token does not own cell {record.name!r} generation {record.generation}")
    return context.idempotency_key not in record.idempotency_keys


def assert_owns_record(record: FleetCellRecord, cell_id: str, context: MutationContext, *, action: str) -> None:
    """Reject a destructive provider call when ``context`` does not own ``record``."""

    if context.generation < record.generation or (
        context.generation == record.generation
        and record.fencing_token is not None
        and record.fencing_token != context.fencing_token
    ):
        raise StaleMutationError(
            f"generation {context.generation} does not own cell {cell_id!r} "
            f"generation {record.generation}; refusing to {action}"
        )


def stamp_mutation(record: FleetCellRecord, context: MutationContext) -> None:
    """Advance record fence metadata and keep a bounded idempotency window."""

    record.generation = context.generation
    record.fencing_token = context.fencing_token
    record.idempotency_keys = [*record.idempotency_keys, context.idempotency_key][-64:]


def status_observation(cell_id: str, state: CapacityStatus, generation: int = 0) -> CellObservation:
    """Build a minimal timestamped observation for ABSENT/DRAINING/RELEASED responses."""

    return CellObservation(cell_id=cell_id, state=state, generation=generation, observed_at=datetime.now(UTC))


def absent_observation(cell_id: str) -> CellObservation:
    return status_observation(cell_id, CapacityStatus.ABSENT, 0)


def disowned_observation(
    cell_id: str,
    generation: int,
    *,
    provider: str,
    resource_id: str,
    detail: str,
    capacity_backend: str | None = None,
) -> CellObservation:
    """Report leaked provider hardware that disagrees with the cell's active fence."""

    return CellObservation(
        cell_id=cell_id,
        state=CapacityStatus.NEEDS_RECREATE,
        generation=generation,
        execution_endpoint=None,
        observed_at=datetime.now(UTC),
        metadata={
            "provider": provider,
            "capacity_backend": capacity_backend or provider,
            "resource_id": resource_id,
            "detail": detail,
        },
    )


def required_string(desired: tp.Mapping[str, JsonValue], name: str, *, label: str) -> str:
    value = desired.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} capacity field {name!r} must be a non-empty string")
    return value.strip()


def optional_string(desired: tp.Mapping[str, JsonValue], name: str, *, label: str) -> str | None:
    value = desired.get(name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} capacity field {name!r} must be a non-empty string when set")
    return value.strip()


def nested_options(desired: tp.Mapping[str, JsonValue]) -> JsonObject:
    for key in ("provider_config", "provider_options"):
        if is_json_object(value := desired.get(key)):
            return value
    return {}


def attach_accelerator_metadata(metadata: JsonObject, accelerator_type: str | None) -> None:
    if (accelerator := describe_cell_accelerator(accelerator_type=accelerator_type)) is None:
        metadata.pop(CELL_ACCELERATOR_METADATA_KEY, None)
    else:
        metadata[CELL_ACCELERATOR_METADATA_KEY] = accelerator.as_metadata()


class FencedCapacityDriverBase:
    """Shared fenced state-store scaffolding inherited by built-in capacity drivers."""

    provider_name: str
    execution_backend: str
    capacity_classes: tuple[str, ...]
    _field_label: str = ""

    def __init__(self, state: FleetStateStore | None = None) -> None:
        self.state = state or FleetStateStore.from_uri(None)
        self._mutation_lock = RLock()

    _accept_mutation = staticmethod(accept_mutation)
    _stamp = staticmethod(stamp_mutation)
    _options = staticmethod(nested_options)
    _nested_options = _options

    def _required_string(self, desired: tp.Mapping[str, JsonValue], name: str) -> str:
        return required_string(desired, name, label=self._field_label or self.provider_name)

    def _optional_string(self, desired: tp.Mapping[str, JsonValue], name: str) -> str | None:
        return optional_string(desired, name, label=self._field_label or self.provider_name)

    def _validate_contract(
        self,
        desired: tp.Mapping[str, JsonValue],
        *,
        allowed_backends: tp.Collection[str] | None = None,
        check_provider: bool = True,
        normalize_backend: bool = False,
        class_hint: str = "",
    ) -> str:
        label = self._field_label or self.provider_name
        if check_provider and (prov := self._required_string(desired, "provider")) != self.provider_name:
            raise ValueError(f"{label} capacity requires provider {self.provider_name!r}, got {prov!r}")
        backend = self._required_string(desired, "capacity_backend")
        if normalize_backend:
            backend = backend.replace("_", "-")
        valid_backends = allowed_backends if allowed_backends is not None else (self.provider_name,)
        if backend not in valid_backends:
            raise ValueError(f"{label} capacity requires capacity_backend {self.provider_name!r}, got {backend!r}")
        if (executor := self._required_string(desired, "executor")) != self.execution_backend:
            raise ValueError(f"{label} capacity requires executor {self.execution_backend!r}, got {executor!r}")
        cap_class = self._required_string(desired, "capacity_class").replace("_", "-")
        if cap_class not in self.capacity_classes:
            raise ValueError(
                f"unsupported {label} capacity class {cap_class!r}; choose one of {', '.join(self.capacity_classes)}"
                f"{class_hint}"
            )
        return cap_class

    def _base_metadata(self, record: FleetCellRecord, *, resource_prefix: str | None = None) -> JsonObject:
        return {
            "provider": self.provider_name,
            "capacity_backend": self.provider_name,
            "resource_id": f"{resource_prefix or self.provider_name}:{record.name}",
            "desired_state": record.desired_state,
            "provider_generation": record.provider_generation,
            **record.metadata,
        }

    @contextmanager
    def _exclusive_lease(self, cell_id: str, action: str) -> tp.Iterator[None]:
        try:
            with self._mutation_lock, self.state.exclusive():
                yield
        except StaleFenceError as exc:
            raise StaleMutationError(f"cell {cell_id!r} lost its fleet mutation lease during {action}") from exc

    def _mutate_or_create_locked(
        self, cell_id: str, mutate: tp.Callable[[FleetCellRecord], None], context: MutationContext
    ) -> FleetCellRecord:
        try:
            return self.state.mutate_or_create_record(cell_id, mutate, generation=context.generation)
        except StaleFenceError as exc:
            raise StaleMutationError(str(exc)) from exc

    def _mutate_locked(
        self, cell_id: str, mutate: tp.Callable[[FleetCellRecord], None], context: MutationContext
    ) -> FleetCellRecord | None:
        try:
            return self.state.mutate_record(cell_id, mutate, generation=context.generation)
        except FleetCellNotRegisteredError:
            return None
        except StaleFenceError as exc:
            raise StaleMutationError(str(exc)) from exc

    def _fenced_mutate_or_create(
        self, cell_id: str, mutate: tp.Callable[[FleetCellRecord], None], context: MutationContext
    ) -> FleetCellRecord:
        with self._mutation_lock, self.state.exclusive():
            return self._mutate_or_create_locked(cell_id, mutate, context)

    def _fenced_mutate(
        self, cell_id: str, mutate: tp.Callable[[FleetCellRecord], None], context: MutationContext
    ) -> FleetCellRecord | None:
        with self._mutation_lock, self.state.exclusive():
            return self._mutate_locked(cell_id, mutate, context)

    def _fenced_drain(
        self,
        cell_id: str,
        context: MutationContext,
        *,
        check_accept: bool = False,
        before_drain: tp.Callable[[FleetCellRecord], None] | None = None,
    ) -> FleetCellRecord | None:
        with self._mutation_lock, self.state.exclusive():

            def mutate(record: FleetCellRecord) -> None:
                if check_accept and not self._accept_mutation(record, context):
                    return
                if before_drain is not None:
                    before_drain(record)
                record.desired_state = "down"
                record.state = CapacityStatus.DRAINING
                self._stamp(record, context)

            try:
                return self.state.drain_record(cell_id, context.generation, context.fencing_token, mutate)
            except StaleFenceError as exc:
                raise StaleMutationError(str(exc)) from exc

    def _tombstone_locked(
        self,
        cell_id: str,
        context: MutationContext,
        *,
        release_label: str = "release",
        metadata: tp.Mapping[str, JsonValue] | None = None,
        on_owned: tp.Callable[[FleetCellRecord], None] | None = None,
        always_stamp: bool = False,
    ) -> CellObservation:
        def owned(record: FleetCellRecord) -> bool:
            accepted = self._accept_mutation(record, context)
            if always_stamp or accepted:
                self._stamp(record, context)
            if record.generation != context.generation or record.fencing_token != context.fencing_token:
                raise StaleMutationError(f"cell {cell_id!r} changed ownership before {release_label}")
            if on_owned is not None:
                on_owned(record)
            return True

        try:
            self.state.tombstone_record(cell_id, context.generation, context.fencing_token, owned, metadata=metadata)
        except StaleFenceError as exc:
            raise StaleMutationError(str(exc)) from exc
        return status_observation(cell_id, CapacityStatus.RELEASED, context.generation)

    def _fenced_tombstone(
        self,
        cell_id: str,
        context: MutationContext,
        *,
        release_label: str = "release",
        metadata: tp.Mapping[str, JsonValue] | None = None,
        on_owned: tp.Callable[[FleetCellRecord], None] | None = None,
    ) -> CellObservation:
        with self._mutation_lock, self.state.exclusive():
            return self._tombstone_locked(
                cell_id, context, release_label=release_label, metadata=metadata, on_owned=on_owned
            )

    def _owner_revalidator(
        self,
        cell_id: str,
        *,
        generation: int,
        fencing_token: str,
        provider_generation: int,
        desired_state: str | None = None,
    ) -> tp.Callable[[str], None]:
        def revalidate(phase: str) -> None:
            try:
                self.state.require_lease()
                record = self.state.get(cell_id)
                self.state.require_lease()
            except StaleFenceError as exc:
                raise StaleMutationError(f"cell {cell_id!r} lost its fleet mutation lease {phase}") from exc
            if not (
                record is not None
                and record.generation == generation
                and record.fencing_token == fencing_token
                and record.provider_generation == provider_generation
                and (desired_state is None or record.desired_state == desired_state)
            ):
                raise StaleMutationError(f"cell {cell_id!r} changed durable ownership {phase}")

        return revalidate

    @staticmethod
    def _validate_tombstone_replay(
        cell_id: str,
        context: MutationContext,
        tombstone: JsonObject | None,
        *,
        cleanup_key: str,
        on_malformed: tp.Callable[[str], Exception],
    ) -> JsonObject | None:
        if tombstone is None:
            return None
        gen = tombstone.get("generation")
        if isinstance(gen, bool) or not isinstance(gen, int):
            raise on_malformed("generation")
        if context.generation != gen:
            rel = "older than" if context.generation < gen else "newer than"
            raise StaleMutationError(
                f"generation {context.generation} is {rel} released cell {cell_id!r} generation {gen}; "
                "an exact release replay is required without a live record"
            )
        if tombstone.get("fencing_token") != context.fencing_token:
            raise StaleMutationError(f"fencing token does not own released cell {cell_id!r} generation {gen}")
        cleanup = tombstone.get(cleanup_key)
        if cleanup is not None and not is_json_object(cleanup):
            raise on_malformed("cleanup")
        return cleanup

    def _persist_public_ingress_ports(self, cell_id: str, requested: tuple[int, ...]) -> bool:
        from eyvan.capacity.providers.gcp.native_worker_ingress import public_ingress_ports_from_metadata

        def persist(cur: FleetCellRecord) -> None:
            cur.metadata["public_ingress_ports"] = sorted(
                {*public_ingress_ports_from_metadata(cur.metadata), *requested}
            )

        with self._mutation_lock, self.state.exclusive():
            try:
                self.state.mutate_record(cell_id, persist)
            except FleetCellNotRegisteredError:
                return False
        return True

    def _validate_flattened_desired(
        self,
        desired: tp.Mapping[str, JsonValue],
        *,
        allowed_backends: frozenset[str],
        required_fields: tuple[str, ...],
    ) -> JsonObject:
        label = self._field_label or self.provider_name
        cap_class = self._validate_contract(
            desired, allowed_backends=allowed_backends, check_provider=False, normalize_backend=True
        )
        options = self._options(desired)
        flattened: JsonObject = {**options, **{k: v for k, v in desired.items() if k not in options}}
        flattened["capacity_class"] = cap_class.replace("-", "_")
        for name in required_fields:
            if not isinstance(flattened.get(name), str) or not str(flattened[name]).strip():
                raise ValueError(f"{label} capacity field {name!r} must be a non-empty string")
        return flattened


class TaggedInstanceCapacityDriver(FencedCapacityDriverBase):
    """Shared lifecycle for single-instance, tag-fenced cloud capacity drivers (EC2, Azure VM)."""

    accelerator_types: tuple[str, ...] = ("cpu", "gpu")
    capacity_classes: tuple[str, ...] = ("on-demand", "spot", "reserved")
    execution_backend: str = "eyvan-native"
    _resource_prefix: str
    _instance_meta_key: str
    _disowned_detail: str
    _delete_action: str
    _allowed_backends: frozenset[str]
    _required_fields: tuple[str, ...]

    def capabilities(self) -> CellCapabilities:
        return CellCapabilities(
            provider=self.provider_name,
            executor=self.execution_backend,
            accelerator_types=self.accelerator_types,
            capacity_classes=self.capacity_classes,
            capacity_backends=(self.provider_name,),
            supports_callables=True,
            supports_checkpoint=True,
            max_gang_replicas=1,
            supports_exec=False,
            resource_enforcement="none",
        )

    @staticmethod
    def _tags_match_record(tags: tp.Mapping[str, str], record: FleetCellRecord, gen_tag: str, fence_tag: str) -> bool:
        return tags.get(gen_tag) == str(record.generation) and (
            record.fencing_token is None or tags.get(fence_tag) == record.fencing_token
        )

    def _fetch_owned(self, record: FleetCellRecord) -> tp.Any:
        raise NotImplementedError

    def _has_disowned(self, record: FleetCellRecord) -> bool:
        raise NotImplementedError

    def _launch_instance(self, cell_id: str, document: JsonObject, context: MutationContext) -> tp.Any:
        raise NotImplementedError

    def _terminate_cell_instances(self, cell_id: str) -> None:
        raise NotImplementedError

    def _instance_id(self, instance: tp.Any) -> str:
        raise NotImplementedError

    def _instance_state_and_endpoint(
        self, instance: tp.Any, fallback_endpoint: str | None
    ) -> tuple[CapacityStatus | None, str | None, JsonObject, CapacityProviderFailureCode | None]:
        raise NotImplementedError

    def _region_from_document(self, document: JsonObject) -> str:
        return str(document["region"])

    def _validate_desired(self, desired: tp.Mapping[str, JsonValue]) -> JsonObject:
        return self._validate_flattened_desired(
            desired, allowed_backends=self._allowed_backends, required_fields=self._required_fields
        )

    def observe(self, cell_id: str) -> CellObservation:
        if (record := self.state.get(cell_id)) is None:
            return absent_observation(cell_id)
        instance = self._fetch_owned(record)
        if self._has_disowned(record):
            return disowned_observation(
                record.name,
                record.generation,
                provider=self.provider_name,
                resource_id=f"{self._resource_prefix}:{record.name}",
                detail=self._disowned_detail,
            )
        return self._observation(record, instance)

    def _observation(self, record: FleetCellRecord, instance: tp.Any) -> CellObservation:
        metadata = self._base_metadata(record, resource_prefix=self._resource_prefix)
        state = record.state
        endpoint = None
        failure_code = None
        if record.desired_state == "up":
            endpoint = record.execution_endpoint
            if instance is not None:
                new_state, endpoint, extra_meta, failure_code = self._instance_state_and_endpoint(instance, endpoint)
                metadata.update(extra_meta)
                if new_state is not None:
                    state = new_state
            elif record.state is not CapacityStatus.ABSENT:
                state = CapacityStatus.WAITING
                endpoint = None
        return CellObservation(
            cell_id=record.name,
            state=state,
            generation=record.generation,
            execution_endpoint=endpoint,
            observed_at=datetime.now(UTC),
            runtime_process_count=1,
            failure_code=failure_code,
            metadata=metadata,
        )

    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        document = self._validate_desired(desired)

        def claim(record: FleetCellRecord) -> None:
            if not self._accept_mutation(record, context):
                return
            record.desired_state = "up"
            record.zone = str(document.get("zone") or "") or None
            record.accelerator_type = str(desired.get("accelerator_type") or "cpu")
            record.capacity_class = str(document["capacity_class"]).replace("_", "-")
            record.metadata["capacity_backend"] = self.provider_name
            record.metadata["region"] = self._region_from_document(document)
            self._stamp(record, context)

        record = self._fenced_mutate_or_create(cell_id, claim, context)
        existing = self._fetch_owned(record) or self._launch_instance(cell_id, document, context)
        new_state, endpoint = self._instance_state_and_endpoint(existing, None)[:2]

        def record_instance(cur: FleetCellRecord) -> None:
            cur.metadata[self._instance_meta_key] = self._instance_id(existing)
            cur.provider_generation = max(cur.provider_generation, context.generation)
            cur.state = CapacityStatus.HEALTHY if new_state is CapacityStatus.HEALTHY else CapacityStatus.WAITING
            if new_state is CapacityStatus.HEALTHY:
                cur.execution_endpoint = endpoint

        return self._observation(self._fenced_mutate(cell_id, record_instance, context) or record, existing)

    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation:
        if (record := self.state.get(cell_id)) is None:
            return self.observe(cell_id)
        instance = self._fetch_owned(record)
        new_state, endpoint = (
            self._instance_state_and_endpoint(instance, None)[:2] if instance is not None else (None, None)
        )

        def mutate(cur: FleetCellRecord) -> None:
            if not self._accept_mutation(cur, context):
                return
            if instance is None:
                cur.execution_endpoint = None
                cur.metadata.pop(self._instance_meta_key, None)
                if cur.desired_state == "up":
                    cur.state = CapacityStatus.WAITING
            else:
                cur.metadata[self._instance_meta_key] = self._instance_id(instance)
                if new_state is CapacityStatus.HEALTHY:
                    cur.state = CapacityStatus.HEALTHY
                    cur.execution_endpoint = endpoint
            self._stamp(cur, context)

        updated = self._fenced_mutate(cell_id, mutate, context)
        return self.observe(cell_id) if updated is None else self._observation(updated, instance)

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        if (record := self._fenced_drain(cell_id, context)) is None:
            return status_observation(cell_id, CapacityStatus.DRAINING, context.generation)
        return self._observation(record, self._fetch_owned(record))

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        if (record := self.state.get(cell_id)) is not None:
            assert_owns_record(record, cell_id, context, action=self._delete_action)
            self._terminate_cell_instances(cell_id)
        return self._fenced_tombstone(cell_id, context)


__all__ = (
    "FencedCapacityDriverBase",
    "TaggedInstanceCapacityDriver",
    "absent_observation",
    "accept_mutation",
    "assert_owns_record",
    "attach_accelerator_metadata",
    "disowned_observation",
    "is_positive_int",
    "is_valid_port",
    "nested_options",
    "optional_string",
    "required_string",
    "stamp_mutation",
    "status_observation",
)
