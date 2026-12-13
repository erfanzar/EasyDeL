# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Azure Resource Manager VM transport over httpx with failure classification."""

from __future__ import annotations

import typing as tp
from dataclasses import dataclass, field

import httpx

from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan.capacity.drivers.base import CapacityProviderError, CapacityProviderFailureCode
from eyvan.capacity.providers._common import classify_http_error

API_VERSION = "2024-07-01"
DEFAULT_TIMEOUT_S = 30.0
CONCLUSIVE_ERROR_CODES = frozenset(
    {
        "AuthorizationFailed",
        "InvalidParameter",
        "InvalidResourceReference",
        "InvalidTemplateDeployment",
        "MissingSubscriptionRegistration",
        "ResourceGroupNotFound",
        "SkuNotAvailable",
        "SubscriptionNotFound",
    }
)
CAPACITY_ERROR_CODES = frozenset({"AllocationFailed", "OverconstrainedAllocationRequest", "ZonalAllocationFailed"})
LIVE_PROVISIONING_STATES = frozenset({"Creating", "Updating", "Succeeded", "Failed"})


@dataclass(frozen=True, slots=True)
class AzureVirtualMachine:
    name: str
    provisioning_state: str
    tags: dict[str, str] = field(default_factory=dict)
    private_ip: str | None = None
    nic_ids: tuple[str, ...] = ()
    vm_size: str | None = None
    zone: str | None = None
    eviction_reason: str | None = None


class AzureApi(tp.Protocol):
    def create_or_update_vm(self, name: str, body: JsonObject) -> AzureVirtualMachine: ...
    def get_vm(self, name: str) -> AzureVirtualMachine | None: ...
    def list_vms(self) -> list[AzureVirtualMachine]: ...
    def delete_vm(self, name: str) -> None: ...
    def get_network_interface(self, nic_id: str) -> JsonObject | None: ...


def parse_vm(payload: JsonObject) -> AzureVirtualMachine:
    props = payload.get("properties") if is_json_object(payload.get("properties")) else {}
    hw = props.get("hardwareProfile") if is_json_object(props.get("hardwareProfile")) else {}
    net = props.get("networkProfile") if is_json_object(props.get("networkProfile")) else {}
    ifaces = (
        [i for i in net.get("networkInterfaces") if is_json_object(i)]
        if isinstance(net.get("networkInterfaces"), list)
        else []
    )
    tags = payload.get("tags") if is_json_object(payload.get("tags")) else {}
    zones = payload.get("zones")
    view = props.get("instanceView")
    eviction = (
        next(
            (
                str(s.get("displayStatus") or "evicted")
                for s in view.get("statuses") or []
                if is_json_object(s) and str(s.get("code") or "") == "PowerState/deallocated"
            ),
            None,
        )
        if is_json_object(view) and props.get("priority") == "Spot"
        else None
    )
    return AzureVirtualMachine(
        name=str(payload.get("name") or ""),
        provisioning_state=str(props.get("provisioningState") or "Unknown"),
        tags={str(k): str(v) for k, v in tags.items()},
        private_ip=next(
            (
                str(i["privateIPAddress"])
                for i in ifaces
                if isinstance(i.get("privateIPAddress"), str) and i["privateIPAddress"]
            ),
            None,
        ),
        nic_ids=tuple(str(i["id"]) for i in ifaces if isinstance(i.get("id"), str) and i["id"]),
        vm_size=str(hw["vmSize"]) if hw.get("vmSize") else None,
        zone=str(zones[0]) if isinstance(zones, list) and zones else None,
        eviction_reason=eviction,
    )


def parse_nic_private_ip(payload: JsonObject | None) -> str | None:
    if not is_json_object(payload):
        return None
    props = payload.get("properties") if is_json_object(payload.get("properties")) else {}
    for cfg in props.get("ipConfigurations") if isinstance(props.get("ipConfigurations"), list) else ():
        inner = cfg.get("properties") if is_json_object(cfg) and is_json_object(cfg.get("properties")) else {}
        if isinstance(addr := inner.get("privateIPAddress"), str) and addr:
            return addr
    return None


def failure_for(status_code: int, payload: JsonObject | str) -> CapacityProviderError:
    if isinstance(payload, str):
        code = ""
        msg = payload[:200]
    elif is_json_object(err := payload.get("error")):
        code = str(err.get("code") or "")
        msg = str(err.get("message") or "")[:200]
    else:
        code = ""
        msg = str(payload)[:200]
    return classify_http_error(
        "Azure",
        code=code,
        message=msg,
        status_code=status_code,
        capacity_codes=CAPACITY_ERROR_CODES,
        conclusive_codes=CONCLUSIVE_ERROR_CODES,
        throttle_label="throttling this subscription",
    )


@dataclass
class HttpAzureApi:
    subscription_id: str
    resource_group: str
    location: str
    token: tp.Callable[[], str]
    endpoint: str = "https://management.azure.com"
    timeout_s: float = DEFAULT_TIMEOUT_S
    client: httpx.Client | None = None

    def _path(self, name: str | None = None) -> str:
        base = (
            f"{self.endpoint}/subscriptions/{self.subscription_id}"
            f"/resourceGroups/{self.resource_group}/providers/Microsoft.Compute/virtualMachines"
        )
        return base if name is None else f"{base}/{name}"

    def _call(
        self, method: str, url: str, body: JsonObject | None = None, *, params: tp.Mapping[str, str] | None = None
    ) -> JsonObject | None:
        client = self.client or httpx.Client(timeout=self.timeout_s)
        try:
            resp = client.request(
                method,
                url,
                params={"api-version": API_VERSION, **(params or {})},
                json=body,
                headers={"Authorization": f"Bearer {self.token()}", "Content-Type": "application/json"},
            )
        except httpx.HTTPError as err:
            raise CapacityProviderError(
                f"Azure {method} did not complete: {err}", code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE
            ) from err
        finally:
            if self.client is None:
                client.close()
        if resp.status_code == 404:
            return None
        try:
            decoded = resp.json()
            parsed: JsonObject | str = decoded if is_json_object(decoded) else resp.text
        except ValueError:
            parsed = resp.text
        if resp.status_code >= 400:
            raise failure_for(resp.status_code, parsed)
        return parsed if resp.content and is_json_object(parsed) else None

    def create_or_update_vm(self, name: str, body: JsonObject) -> AzureVirtualMachine:
        return parse_vm(
            self._call("PUT", self._path(name), body) or {"name": name, "properties": {"provisioningState": "Creating"}}
        )

    def get_vm(self, name: str) -> AzureVirtualMachine | None:
        payload = self._call("GET", self._path(name), params={"$expand": "instanceView"})
        return None if payload is None else parse_vm(payload)

    def list_vms(self) -> list[AzureVirtualMachine]:
        payload = self._call("GET", self._path())
        vals = payload.get("value") if payload is not None else None
        return [parse_vm(i) for i in vals if is_json_object(i)] if isinstance(vals, list) else []

    def delete_vm(self, name: str) -> None:
        self._call("DELETE", self._path(name))

    def get_network_interface(self, nic_id: str) -> JsonObject | None:
        return self._call("GET", f"{self.endpoint}/{nic_id.lstrip('/')}")


__all__ = (
    "API_VERSION",
    "CAPACITY_ERROR_CODES",
    "CONCLUSIVE_ERROR_CODES",
    "LIVE_PROVISIONING_STATES",
    "AzureApi",
    "AzureVirtualMachine",
    "HttpAzureApi",
    "failure_for",
    "parse_vm",
)
