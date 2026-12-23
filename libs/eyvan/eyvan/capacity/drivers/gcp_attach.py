# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fenced claims on existing Cloud TPU VMs, without cloud mutations."""

from __future__ import annotations

import contextlib
import logging
import re
import typing as tp
from collections import OrderedDict
from dataclasses import replace
from datetime import datetime
from functools import lru_cache

from eyvan._internal.compat import UTC
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan._internal.network import format_http_ip_endpoint
from eyvan._internal.ssh import SshDestination, SshError, SshTunnelManager
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers._common import FencedCapacityDriverBase, attach_accelerator_metadata, is_valid_port
from eyvan.capacity.drivers.base import (
    CapacityProviderError,
    CapacityProviderFailureCode,
    CellCapabilities,
    CellObservation,
    MutationContext,
    StaleMutationError,
)
from eyvan.capacity.fleet_state import FleetCellRecord, FleetStateSchemaError, FleetStateStore
from eyvan.capacity.providers.gcp.native_worker_ingress import (
    GcloudNativeWorkerPublicIngress,
    ensure_public_ingress_ports,
    normalize_public_ingress_ports,
    public_ingress_ports_from_metadata,
)
from eyvan.capacity.providers.gcp.tpu_nodes import (
    ATTACH_CAPACITY_BACKEND,
    ENDPOINT_MODES,
    GCLOUD_ACCOUNT_PATTERN,
    OPTION_ENDPOINT_MODE,
    OPTION_GCLOUD_ACCOUNT,
    OPTION_NODE_ID,
    OPTION_NODE_NAME,
    OPTION_SSH_ENTRY,
    OPTION_TUNNEL_PORTS,
    OPTION_WORKER_PORT,
    TpuApiError,
    TpuNode,
    TpuNodeApi,
    TpuNodeParseError,
    attach_management_uid,
    validate_node_name,
)
from eyvan.capacity.providers.gcp.tpu_ssh import SshTpuNodeReader, attach_tunnel_spec
from eyvan.config import EyvanSettings

if tp.TYPE_CHECKING:
    from eyvan.capacity.providers.gcp.native_worker_ingress import NativeWorkerPublicIngress

logger = logging.getLogger(__name__)
_PROVISIONING = frozenset({"CREATING", "STARTING", "RESTARTING", "REPAIRING", "REIMAGING", "UNHIDING"})
_TERMINAL = frozenset({"STOPPED", "STOPPING", "TERMINATED", "DELETING", "HIDING", "HIDDEN"})
_MAX_SSH_READERS = 128


def _gcloud_account(options: tp.Mapping[str, JsonValue]) -> str | None:
    if OPTION_GCLOUD_ACCOUNT not in options:
        return None
    account = options[OPTION_GCLOUD_ACCOUNT]
    if not isinstance(account, str) or not re.fullmatch(GCLOUD_ACCOUNT_PATTERN, account):
        raise ValueError("gcp-attach gcloud_account must be a valid email address")
    if options.get(OPTION_SSH_ENTRY) is not None:
        raise ValueError("gcp-attach gcloud_account cannot be used with ssh_entry")
    return account


class TpuNodeReader(tp.Protocol):
    def get_node(self, project: str, zone: str, name: str) -> TpuNode | None: ...


class GcpAttachCapacityDriver(FencedCapacityDriverBase):
    """Observe one existing TPU slice; drain/release only forget its local claim."""

    provider_name = "gcp"
    capacity_kind = "attach"
    execution_backend = "eyvan-native"
    capacity_classes = ("spot", "on-demand", "reserved")
    _field_label = "gcp-attach"

    def __init__(
        self,
        state: FleetStateStore | None = None,
        *,
        api: TpuNodeApi | None = None,
        native_worker_port: int = 8100,
        ssh_reader_factory: tp.Callable[[SshDestination], TpuNodeReader] | None = None,
        tunnels: SshTunnelManager | None = None,
        native_worker_public_ingress: NativeWorkerPublicIngress | None = None,
        supports_exec: bool | None = None,
    ) -> None:
        if not is_valid_port(native_worker_port):
            raise ValueError("native_worker_port must be a TCP port between 1 and 65535")
        super().__init__(state)
        self.api = api or TpuNodeApi()
        # Reuse each login's in-memory bearer cache without changing the default reader.
        self._account_api = lru_cache(maxsize=128)(TpuNodeApi.for_account)
        self.supports_exec = EyvanSettings.from_env().capacity_supports_exec if supports_exec is None else supports_exec
        self.native_worker_port = native_worker_port
        self.ssh_reader_factory = ssh_reader_factory or (lambda entry: SshTpuNodeReader(entry))
        self.tunnels = tunnels or SshTunnelManager()
        self._ssh_readers: OrderedDict[str, TpuNodeReader] = OrderedDict()
        self.native_worker_public_ingress = native_worker_public_ingress

    def capabilities(self) -> CellCapabilities:
        return CellCapabilities(
            provider=self.provider_name,
            executor=self.execution_backend,
            accelerator_types=("tpu",),
            capacity_classes=self.capacity_classes,
            capacity_backends=(ATTACH_CAPACITY_BACKEND,),
            supports_callables=True,
            supports_checkpoint=True,
            supports_exec=self.supports_exec,
            max_gang_replicas=1,
            resource_enforcement="none",
        )

    @staticmethod
    def _access_options(options: tp.Mapping[str, JsonValue], mode: str) -> JsonObject:
        access: JsonObject = {}
        if (account := _gcloud_account(options)) is not None:
            access[OPTION_GCLOUD_ACCOUNT] = account
        if (entry := options.get(OPTION_SSH_ENTRY)) is not None:
            if not isinstance(entry, str):
                raise ValueError("gcp-attach ssh_entry must be an SSH destination string")
            access[OPTION_SSH_ENTRY] = SshDestination.parse(entry).target
        if (worker_port := options.get(OPTION_WORKER_PORT)) is not None:
            if not is_valid_port(worker_port):
                raise ValueError("gcp-attach worker_port must be a TCP port between 1 and 65535")
            access[OPTION_WORKER_PORT] = worker_port
        ports = options.get(OPTION_TUNNEL_PORTS)
        if mode == "tunnel":
            if OPTION_SSH_ENTRY not in access:
                raise ValueError("gcp-attach endpoint_mode tunnel requires ssh_entry")
            if not isinstance(ports, list) or not ports or not all(is_valid_port(p) for p in ports):
                raise ValueError("gcp-attach tunnel_ports must be a non-empty list of TCP ports")
            if len(set(tp.cast(list[int], ports))) != len(ports):
                raise ValueError("gcp-attach tunnel_ports must be distinct")
            access[OPTION_TUNNEL_PORTS] = list(ports)
        elif ports is not None:
            raise ValueError("gcp-attach tunnel_ports apply only to endpoint_mode tunnel")
        return access

    def _validate_desired(self, desired: tp.Mapping[str, JsonValue]) -> tuple[str, str, str, str, str, str, str]:
        for field, expected in (
            ("provider", self.provider_name),
            ("capacity_backend", ATTACH_CAPACITY_BACKEND),
            ("executor", self.execution_backend),
        ):
            if self._required_string(desired, field) != expected:
                raise ValueError(f"gcp-attach capacity requires {field} {expected!r}")
        project = self._required_string(desired, "project")
        zone = self._required_string(desired, "zone")
        for field, val in (("project", project), ("zone", zone)):
            if not all(c.isascii() and (c.isalnum() or c in "-:") for c in val):
                raise ValueError(f"gcp-attach capacity field {field!r} is not a valid GCP identifier")
        if "-" not in zone:
            raise ValueError("gcp-attach zone must include its region and zone suffix")
        accelerator = self._required_string(desired, "accelerator_type").lower()
        capacity_class = self._required_string(desired, "capacity_class").replace("_", "-")
        if capacity_class not in self.capacity_classes:
            raise ValueError("gcp-attach capacity_class must be spot, on-demand, or reserved")
        options = self._nested_options(desired)
        name = validate_node_name(self._required_string(options, OPTION_NODE_NAME))
        node_id = self._required_string(options, OPTION_NODE_ID)
        mode = self._required_string(options, OPTION_ENDPOINT_MODE)
        if mode not in ENDPOINT_MODES:
            raise ValueError(f"gcp-attach endpoint_mode must be one of {', '.join(ENDPOINT_MODES)}")
        for field_name, val in (
            ("node_count", options.get("node_count", 1)),
            ("worker_count", desired.get("worker_count", 1)),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val != 1:
                raise ValueError(f"gcp-attach supports a single TPU slice only ({field_name}=1)")
        return project, zone, accelerator, capacity_class, name, node_id, mode

    def _reader(self, entry: str | None, account: str | None) -> TpuNodeReader:
        if entry is None:
            return self.api if account is None else self._account_api(account)
        if (reader := self._ssh_readers.get(entry)) is not None:
            self._ssh_readers.move_to_end(entry)
            return reader
        reader = self._ssh_readers[entry] = self.ssh_reader_factory(SshDestination.parse(entry))
        if len(self._ssh_readers) > _MAX_SSH_READERS:
            self._ssh_readers.popitem(last=False)
        return reader

    def _node(self, project: str, zone: str, name: str, access: tp.Mapping[str, JsonValue]) -> TpuNode | None:
        entry = access.get(OPTION_SSH_ENTRY)
        if entry is not None and not isinstance(entry, str):
            raise FleetStateSchemaError("attached cell has an invalid ssh_entry")
        try:
            return self._reader(entry, _gcloud_account(access)).get_node(project, zone, name)
        except TpuApiError as exc:
            diag = (
                "could not read attached TPU node"
                + (f" over SSH to {entry}" if entry else "")
                + (f" (HTTP {exc.status})" if exc.status is not None else "")
            )
            code = (
                CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
                if exc.retryable
                else CapacityProviderFailureCode.CONFIGURATION
            )
            raise CapacityProviderError(diag, code=code, retryable=exc.retryable) from None
        except TpuNodeParseError:
            raise CapacityProviderError(
                "attached TPU API returned an invalid node document",
                code=CapacityProviderFailureCode.CONFIGURATION,
                retryable=False,
            ) from None

    def _fetch_record_node(self, record: FleetCellRecord) -> TpuNode | None:
        return self._node(
            str(record.project),
            str(record.zone),
            str(record.metadata[OPTION_NODE_NAME]),
            record.metadata,
        )

    @staticmethod
    def _node_mismatch(
        node: TpuNode | None, *, node_id: object, accelerator: str | None, capacity_class: str | None, mismatch_msg: str
    ) -> tuple[CapacityProviderFailureCode, str] | None:
        if node is None:
            return (
                CapacityProviderFailureCode.PREEMPTED
                if capacity_class == "spot"
                else CapacityProviderFailureCode.PROVIDER_ERROR,
                "attached TPU no longer exists; re-run eyvan gcp connect",
            )
        if node.node_id != node_id:
            return (
                CapacityProviderFailureCode.PROVIDER_ERROR,
                "TPU was recreated under the same name; re-run eyvan gcp connect",
            )
        if node.accelerator_type != accelerator or node.capacity_class.value.replace("_", "-") != capacity_class:
            return CapacityProviderFailureCode.CONFIGURATION, mismatch_msg
        return None

    def _metadata(self, record: FleetCellRecord, node: TpuNode | None = None) -> JsonObject:
        metadata: JsonObject = {
            **record.metadata,
            "provider": self.provider_name,
            "capacity_backend": ATTACH_CAPACITY_BACKEND,
            "capacity_kind": self.capacity_kind,
            "resource_id": f"gcp-attach:{record.project}/{record.zone}/{record.metadata[OPTION_NODE_NAME]}",
            "management_uid": record.metadata["management_uid"],
            "provider_generation": 1,
            "project": record.project,
            "zone": record.zone,
            "region": (record.zone or "").rsplit("-", 1)[0],
            "capacity_class": node.capacity_class.value.replace("_", "-") if node else record.capacity_class,
            "tpu_config": {"node_count": 1, "accelerator_type": record.accelerator_type},
            "native_worker_endpoints": [],
        }
        metadata.pop(OPTION_GCLOUD_ACCOUNT, None)
        attach_accelerator_metadata(metadata, record.accelerator_type)
        return metadata

    def _worker_port(self, record: FleetCellRecord) -> int:
        return port if is_valid_port(port := record.metadata.get(OPTION_WORKER_PORT)) else self.native_worker_port

    def _observation(
        self,
        record: FleetCellRecord,
        node: TpuNode | None = None,
        *,
        state: CapacityStatus | None = None,
        failure_code: CapacityProviderFailureCode | None = None,
        detail: str = "",
        connect_tunnel: bool = True,
    ) -> CellObservation:
        metadata = self._metadata(record, node)
        endpoints: tuple[str, ...] = ()
        if state is None:
            if (
                mismatch := self._node_mismatch(
                    node,
                    node_id=record.metadata[OPTION_NODE_ID],
                    accelerator=record.accelerator_type,
                    capacity_class=record.capacity_class,
                    mismatch_msg="attached TPU accelerator type or capacity class no longer matches its claim",
                )
            ) is not None:
                state = CapacityStatus.NEEDS_RECREATE
                failure_code, detail = mismatch
            else:
                assert node is not None
                if node.state == "PREEMPTED" or (node.state == "DELETING" and node.spot):
                    state = CapacityStatus.NEEDS_RECREATE
                    failure_code = CapacityProviderFailureCode.PREEMPTED
                    detail = "attached TPU was reclaimed by the provider"
                elif node.state in _TERMINAL:
                    state = CapacityStatus.NEEDS_RECREATE
                    detail = f"attached TPU is {node.state}"
                elif node.state in _PROVISIONING:
                    state = CapacityStatus.PROVISIONING
                elif node.state == "READY":
                    if node.health not in (None, "HEALTHY"):
                        state = CapacityStatus.UNAVAILABLE
                        detail = "attached TPU is not healthy"
                    else:
                        addresses = node.endpoint_ips(str(record.metadata[OPTION_ENDPOINT_MODE]))
                        state = CapacityStatus.HEALTHY if addresses else CapacityStatus.PROVISIONING
                        if addresses:
                            endpoints, problem = self._endpoints(record, addresses, connect_tunnel=connect_tunnel)
                            if problem is not None:
                                state, failure_code, detail = problem
                else:
                    state = CapacityStatus.UNAVAILABLE
                    detail = "attached TPU state is unknown"
        metadata["native_worker_endpoints"] = list(endpoints)
        return CellObservation(
            cell_id=record.name,
            state=state,
            generation=record.generation,
            execution_endpoint=endpoints[0] if endpoints else None,
            detail=detail,
            observed_at=datetime.now(UTC),
            metadata=metadata,
            observed_tpu_vms=len(node.hosts) if node else None,
            runtime_process_count=len(node.hosts) if node else None,
            failure_code=failure_code,
        )

    def _endpoints(
        self, record: FleetCellRecord, addresses: tuple[str, ...], *, connect_tunnel: bool
    ) -> tuple[tuple[str, ...], tuple[CapacityStatus, CapacityProviderFailureCode, str] | None]:
        if record.metadata.get(OPTION_ENDPOINT_MODE) != "tunnel":
            port = self._worker_port(record)
            return tuple(format_http_ip_endpoint(a, port) for a in addresses), None
        ports = record.metadata.get(OPTION_TUNNEL_PORTS)
        entry = record.metadata.get(OPTION_SSH_ENTRY)
        if not isinstance(ports, list) or not isinstance(entry, str) or len(ports) != len(addresses):
            return (), (
                CapacityStatus.UNAVAILABLE,
                CapacityProviderFailureCode.CONFIGURATION,
                "attached TPU host count no longer matches its tunnel ports; re-run eyvan gcp connect",
            )
        spec = attach_tunnel_spec(
            management_uid=str(record.metadata["management_uid"]),
            entry=SshDestination.parse(entry),
            internal_ips=addresses,
            worker_port=self._worker_port(record),
            local_ports=[int(tp.cast(int, p)) for p in ports],
        )
        if connect_tunnel:
            try:
                self.tunnels.ensure(spec)
            except (SshError, OSError, ValueError) as exc:
                return (), (
                    CapacityStatus.UNOBSERVED,
                    CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
                    f"SSH tunnel to the attached TPU is down: {exc}",
                )
        return tuple(f"http://{fwd.bind}:{fwd.local_port}" for fwd in spec.forwards), None

    def _is_public_api_claim(self, record: FleetCellRecord) -> bool:
        return (
            record.metadata.get(OPTION_ENDPOINT_MODE) == "public"
            and not record.metadata.get(OPTION_SSH_ENTRY)
            and isinstance(record.project, str)
            and bool(record.project)
        )

    def _ensure_ingress(self, record: FleetCellRecord, node: TpuNode, ports: tuple[int, ...], *, label: str) -> None:
        ingress = self.native_worker_public_ingress
        tag = getattr(ingress, "network_tag", None)
        if ingress is None or not isinstance(tag, str) or tag not in node.tags or not self._is_public_api_claim(record):
            return
        try:
            if isinstance(ingress, GcloudNativeWorkerPublicIngress) and (account := _gcloud_account(record.metadata)):
                runner = ingress.runner
                ingress = replace(ingress, runner=lambda args: runner((*args, f"--account={account}")))
            ensure_public_ingress_ports(ingress, project=str(record.project), network=node.network, ports=ports)
        except (CapacityProviderError, OSError, ValueError) as exc:
            logger.warning("attached cell %s %s ingress could not be ensured: %s", record.name, label, exc)

    def ensure_cell_public_ingress_ports(self, cell_id: str, ports: tp.Sequence[int]) -> tuple[int, ...]:
        requested = normalize_public_ingress_ports(ports)
        tag = getattr(self.native_worker_public_ingress, "network_tag", None)
        if not requested or not isinstance(tag, str) or not tag:
            return ()
        record = self.state.get(cell_id)
        if record is None or not self._is_public_api_claim(record):
            return ()
        try:
            node = self._fetch_record_node(record)
        except CapacityProviderError:
            return ()
        if node is None or tag not in node.tags:
            return ()
        existing = public_ingress_ports_from_metadata(record.metadata)
        merged = tuple(sorted({*existing, *requested}))
        if merged != existing and not self._persist_public_ingress_ports(cell_id, requested):
            return ()
        self._ensure_ingress(record, node, (self._worker_port(record), *merged), label="workload")
        return merged

    def _read_observation(self, record: FleetCellRecord, *, refresh_ingress: bool = False) -> CellObservation:
        if record.desired_state == "down":
            return self._observation(record, state=CapacityStatus.DRAINING)
        try:
            node = self._fetch_record_node(record)
        except CapacityProviderError as exc:
            return self._observation(
                record,
                state=CapacityStatus.UNOBSERVED if exc.retryable else CapacityStatus.UNAVAILABLE,
                failure_code=exc.code,
                detail=exc.diagnostic,
            )
        if refresh_ingress and node is not None:
            self._ensure_ingress(
                record,
                node,
                (self._worker_port(record), *public_ingress_ports_from_metadata(record.metadata)),
                label="worker",
            )
        return self._observation(record, node)

    def observe(self, cell_id: str) -> CellObservation:
        if (record := self.state.get(cell_id)) is not None:
            return self._read_observation(record)
        tombstone = self.state.cell_tombstone(cell_id)
        generation = tombstone.get("generation") if tombstone else 0
        if isinstance(generation, bool) or not isinstance(generation, int):
            raise FleetStateSchemaError("attached cell tombstone has an invalid generation")
        state = (
            CapacityStatus.DRAINING
            if tombstone and tombstone.get("state") == CapacityStatus.DRAINING
            else (CapacityStatus.RELEASED if tombstone else CapacityStatus.ABSENT)
        )
        meta = tombstone.get("metadata") if tombstone else None
        return CellObservation(
            cell_id=cell_id,
            state=state,
            generation=generation,
            metadata=dict(meta) if isinstance(meta, dict) else {},
            observed_at=datetime.now(UTC),
        )

    def _check_tombstone_fence(self, cell_id: str, context: MutationContext) -> None:
        tombstone = self.state.cell_tombstone(cell_id)
        if (
            isinstance(fenced_gen := tombstone.get("generation") if tombstone else None, int)
            and context.generation <= fenced_gen
        ):
            raise StaleMutationError(f"cell {cell_id!r} was already drained or released at this generation")

    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        project, zone, accelerator, capacity_class, name, node_id, mode = self._validate_desired(desired)
        access = self._access_options(self._nested_options(desired), mode)
        with self._mutation_lock, self.state.exclusive():
            if (existing := self.state.get(cell_id)) is not None:
                self._accept_mutation(existing, context)
            self._check_tombstone_fence(cell_id, context)
        node = self._node(project, zone, name, access)
        if (
            mismatch := self._node_mismatch(
                node,
                node_id=node_id,
                accelerator=accelerator,
                capacity_class=capacity_class,
                mismatch_msg="attached TPU accelerator_type or capacity_class does not match the provider",
            )
        ) is not None:
            raise CapacityProviderError(mismatch[1], code=CapacityProviderFailureCode.CONFIGURATION, retryable=False)
        assert node is not None
        uid = attach_management_uid(project=project, zone=zone, name=name, node_id=node_id)
        with self._mutation_lock, self.state.exclusive():
            self._check_tombstone_fence(cell_id, context)

            def mutate(record: FleetCellRecord) -> None:
                if record.metadata.get("capacity_kind") not in (None, self.capacity_kind):
                    raise ValueError("gcp-attach cannot take over another capacity kind")
                if (old_uid := record.metadata.get("management_uid")) is not None and old_uid != uid:
                    raise ValueError("gcp-attach cannot retarget an existing cell; release its claim first")
                if not self._accept_mutation(record, context):
                    return
                record.project = project
                record.zone = zone
                record.accelerator_type = accelerator
                record.capacity_class = capacity_class
                record.provider_generation = 1
                record.desired_state = "up"
                record.metadata.update(
                    {
                        "provider": self.provider_name,
                        "capacity_backend": ATTACH_CAPACITY_BACKEND,
                        "capacity_kind": self.capacity_kind,
                        "management_uid": uid,
                        OPTION_NODE_NAME: name,
                        OPTION_NODE_ID: node_id,
                        OPTION_ENDPOINT_MODE: mode,
                    }
                )
                for key in (OPTION_GCLOUD_ACCOUNT, OPTION_SSH_ENTRY, OPTION_TUNNEL_PORTS, OPTION_WORKER_PORT):
                    if key in access:
                        record.metadata[key] = access[key]
                    else:
                        record.metadata.pop(key, None)
                record.state = self._observation(record, node, connect_tunnel=False).state
                self._stamp(record, context)

            record = self._mutate_or_create_locked(cell_id, mutate, context)
        return self._observation(record, node)

    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation:
        record = self._fenced_mutate(
            cell_id, lambda r: self._stamp(r, context) if self._accept_mutation(r, context) else None, context
        )
        return self.observe(cell_id) if record is None else self._read_observation(record, refresh_ingress=True)

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        record = self._fenced_drain(cell_id, context, check_accept=True)
        return self.observe(cell_id) if record is None else self._observation(record, state=CapacityStatus.DRAINING)

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._mutation_lock, self.state.exclusive():
            previous = self.state.cell_tombstone(cell_id)
            released_meta: JsonObject = {
                "capacity_kind": self.capacity_kind,
                "metadata": previous.get("metadata", {}) if previous else {},
            }
            self._tombstone_locked(
                cell_id,
                context,
                release_label="attach release",
                metadata=released_meta,
                on_owned=lambda r: released_meta.__setitem__("metadata", self._metadata(r)),
            )
        if is_json_object(released := released_meta.get("metadata")) and released.get(OPTION_ENDPOINT_MODE) == "tunnel":
            with contextlib.suppress(Exception):
                self.tunnels.stop(f"attach-{released['management_uid']}")
        return self.observe(cell_id)


__all__ = ("GcpAttachCapacityDriver",)
