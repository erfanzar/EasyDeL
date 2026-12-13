# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Narrow local-development ingress for profile-managed native GCP workers."""

from __future__ import annotations

import ipaddress
import os
import re
import subprocess
import typing as tp
from dataclasses import dataclass, field

import httpx

from eyvan._internal.compat import StrEnum
from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan.capacity.drivers.base import CapacityProviderError, CapacityProviderFailureCode
from eyvan.capacity.providers._common import (
    decode_json_object,
    gcloud_failed_detail,
    gcloud_list_json,
    gcloud_not_found,
    run_gcloud_subprocess,
    short_sha256,
)

_DEFAULT_NETWORK = "default"
_FIREWALL_PRIORITY = 1000
_INGRESS_DESCRIPTION_PREFIX = "eyvan-native-worker-ingress:v1"
DEFAULT_INGRESS_TIMEOUT_S = 300.0
_NETWORK_NAME_RE = re.compile(r"^[a-z](?:[-a-z0-9]{0,61}[a-z0-9])?$")
_PROJECT_ID_RE = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
_NETWORK_REF_RE = re.compile(
    r"^(?:https://www\.googleapis\.com/compute/v1/)?projects/"
    r"(?P<project>[a-z][a-z0-9-]{4,28}[a-z0-9])/global/networks/"
    r"(?P<name>[a-z](?:[-a-z0-9]{0,61}[a-z0-9])?)$"
)


def _managed_rule_name(network: FirewallNetworkReference, network_tag: str, port: int) -> str:
    return f"{network_tag}-p{port}-{short_sha256(network.canonical_name, 12)}"


class NativeWorkerEndpointMode(StrEnum):
    PRIVATE = "private"
    PROFILE_MANAGED_PUBLIC = "profile-managed-public"


class NativeWorkerIngressError(CapacityProviderError):
    """Base error for profile-managed public native-worker ingress."""


class PublicIpv4ResolutionError(NativeWorkerIngressError):
    def __init__(self, diagnostic: str, *, _endpoint_failures: tp.Sequence[str] = ()) -> None:
        super().__init__(diagnostic, code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE, retryable=True)
        self.endpoint_failures = tuple(_endpoint_failures)


class GcloudFirewallRuleError(NativeWorkerIngressError): ...


class FirewallRuleConflictError(GcloudFirewallRuleError): ...


class PublicIpv4Resolver(tp.Protocol):
    def resolve(self) -> ipaddress.IPv4Address: ...


class GcloudCommandRunner(tp.Protocol):
    def __call__(self, args: tp.Sequence[str]) -> subprocess.CompletedProcess[str]: ...


class NativeWorkerPublicIngress(tp.Protocol):
    def ensure(self, *, project: str, network: str | None, port: int) -> str: ...


@dataclass(frozen=True, slots=True)
class FirewallNetworkReference:
    project: str
    name: str

    @classmethod
    def from_config(cls, *, capacity_project: str, network: str | None) -> FirewallNetworkReference:
        _validate_project_id(capacity_project, field_name="capacity project")
        if network is None:
            return cls(project=capacity_project, name=_DEFAULT_NETWORK)
        if not isinstance(network, str) or not network or network != network.strip():
            raise NativeWorkerIngressError("native worker network must be a non-empty trimmed string when set")
        if (m := _NETWORK_REF_RE.fullmatch(network)) is not None:
            return cls(project=m.group("project"), name=m.group("name"))
        if _NETWORK_NAME_RE.fullmatch(network) is None:
            raise NativeWorkerIngressError("native worker network must be a valid VPC name")
        return cls(project=capacity_project, name=network)

    @classmethod
    def from_gcloud_value(cls, value: str) -> FirewallNetworkReference:
        if not isinstance(value, str) or not value or value != value.strip():
            raise FirewallRuleConflictError("managed firewall rule returned an invalid network reference")
        if (m := _NETWORK_REF_RE.fullmatch(value)) is None:
            raise FirewallRuleConflictError("managed firewall rule returned an unsupported network reference")
        return cls(project=m.group("project"), name=m.group("name"))

    @property
    def canonical_name(self) -> str:
        return f"projects/{self.project}/global/networks/{self.name}"


@dataclass(frozen=True, slots=True)
class FirewallRuleSpec:
    network: FirewallNetworkReference
    network_tag: str
    port: int
    source_range: ipaddress.IPv4Network

    def __post_init__(self) -> None:
        _validate_network_tag(self.network_tag)
        _validate_port(self.port)
        if self.source_range.prefixlen != 32:
            raise NativeWorkerIngressError("native worker ingress source range must be one IPv4 /32")
        if len(self.rule_name) > 63:
            raise NativeWorkerIngressError("native worker ingress tag is too long to derive a GCP firewall rule name")

    @property
    def rule_name(self) -> str:
        return _managed_rule_name(self.network, self.network_tag, self.port)

    @property
    def description(self) -> str:
        return f"{_INGRESS_DESCRIPTION_PREFIX}:{self.network_tag}"

    @property
    def source_range_text(self) -> str:
        return self.source_range.with_prefixlen

    def _cmd(self, action: str, *extra: str) -> tuple[str, ...]:
        return ("compute", "firewall-rules", action, self.rule_name, "--project", self.network.project, *extra)

    def _mutation_common(self) -> tuple[str, ...]:
        return (
            f"--priority={_FIREWALL_PRIORITY}",
            f"--allow=tcp:{self.port}",
            f"--source-ranges={self.source_range_text}",
            f"--target-tags={self.network_tag}",
            f"--description={self.description}",
        )

    def describe_args(self) -> tuple[str, ...]:
        return self._cmd("describe", "--format=json")

    def create_args(self) -> tuple[str, ...]:
        return self._cmd(
            "create", "--network", self.network.name, "--direction=INGRESS", *self._mutation_common(), "--quiet"
        )

    def update_args(self) -> tuple[str, ...]:
        return self._cmd("update", *self._mutation_common(), "--no-disabled", "--quiet")


@dataclass(frozen=True, slots=True)
class HttpPublicIpv4Resolver:
    endpoints: tuple[str, ...] = (
        "https://checkip.amazonaws.com",
        "https://api.ipify.org",
        "https://ifconfig.me/ip",
        "https://ipv4.icanhazip.com",
    )
    timeout_s: float = 10.0

    def __post_init__(self) -> None:
        if not self.endpoints:
            raise ValueError("public IPv4 resolution requires at least one endpoint")
        if any(not isinstance(ep, str) or not ep.startswith("https://") for ep in self.endpoints):
            raise ValueError("public IPv4 endpoints must be HTTPS URLs")

    def resolve(self) -> ipaddress.IPv4Address:
        failures: list[str] = []
        for ep in self.endpoints:
            try:
                timeout = httpx.Timeout(self.timeout_s, connect=min(self.timeout_s, 4.0))
                with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
                    resp = client.get(ep)
                    resp.raise_for_status()
                if not isinstance(parsed := ipaddress.ip_address(resp.text.strip()), ipaddress.IPv4Address):
                    raise PublicIpv4ResolutionError("discovery returned an IPv6 address")
                return parsed
            except PublicIpv4ResolutionError as exc:
                failures.append(f"{ep}: {exc.diagnostic}")
            except httpx.HTTPError as exc:
                failures.append(f"{ep}: request failed: {exc}")
            except ValueError:
                failures.append(f"{ep}: discovery returned an invalid address")
        raise PublicIpv4ResolutionError(
            "could not determine the local public IPv4 address from any discovery endpoint; "
            "Eyvan did not change firewall ingress",
            _endpoint_failures=failures,
        )


def _gcloud_runner(args: tp.Sequence[str]) -> subprocess.CompletedProcess[str]:
    timeout_s = max(float(os.getenv("EYVAN_GCLOUD_INGRESS_TIMEOUT_S", DEFAULT_INGRESS_TIMEOUT_S)), 1.0)
    try:
        return run_gcloud_subprocess(args, timeout_s=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise CapacityProviderError(
            f"native worker ingress reconciliation timed out after {timeout_s:g}s: gcloud {' '.join(args[:3])}",
            code=CapacityProviderFailureCode.PROVIDER_UNAVAILABLE,
            retryable=True,
        ) from exc


@dataclass(frozen=True, slots=True)
class GcloudNativeWorkerPublicIngress:
    network_tag: str
    public_ipv4_resolver: PublicIpv4Resolver = field(default_factory=HttpPublicIpv4Resolver)
    runner: GcloudCommandRunner = _gcloud_runner

    def __post_init__(self) -> None:
        _validate_network_tag(self.network_tag)

    def ensure(self, *, project: str, network: str | None, port: int) -> str:
        return self.ensure_ports(project=project, network=network, ports=(port,))

    def ensure_ports(self, *, project: str, network: str | None, ports: tp.Sequence[int]) -> str:
        target_net = FirewallNetworkReference.from_config(capacity_project=project, network=network)
        if not (unique_ports := tuple(dict.fromkeys(ports))):
            raise NativeWorkerIngressError("native worker ingress requires at least one TCP port")
        for p in unique_ports:
            _validate_port(p)
        try:
            resolved = self.public_ipv4_resolver.resolve()
        except PublicIpv4ResolutionError:
            if all(self._existing_rule_is_managed(target_net, p) for p in unique_ports):
                return self.network_tag
            raise
        src = ipaddress.IPv4Network(f"{resolved}/32")
        for port in unique_ports:
            spec = FirewallRuleSpec(network=target_net, network_tag=self.network_tag, port=port, source_range=src)
            if (existing := self._describe(spec)) is None:
                created = self.runner(spec.create_args())
                if created.returncode == 0:
                    continue
                if (after := self._describe(spec)) is None:
                    raise _gcloud_op_error("create", spec, created)
                self._reconcile_existing(spec, after)
            else:
                self._reconcile_existing(spec, existing)
        return self.network_tag

    def _existing_rule_is_managed(self, network: FirewallNetworkReference, port: int) -> bool:
        name = _managed_rule_name(network, self.network_tag, port)
        res = self.runner(("compute", "firewall-rules", "describe", name, "--project", network.project, "--format=json"))
        if res.returncode != 0:
            return False
        try:
            raw = decode_json_object(res.stdout, error_cls=GcloudFirewallRuleError, label=f"firewall rule {name!r}")
        except GcloudFirewallRuleError:
            return False
        parsed = _parse_managed_rule(raw) if raw.get("disabled", False) is False else None
        return (
            parsed is not None
            and parsed.name == name
            and parsed.network == network
            and parsed.network_tag == self.network_tag
            and parsed.port == port
        )

    def _describe(self, spec: FirewallRuleSpec) -> JsonObject | None:
        res = self.runner(spec.describe_args())
        if res.returncode == 0:
            return decode_json_object(
                res.stdout, error_cls=GcloudFirewallRuleError, label=f"firewall rule {spec.rule_name!r}"
            )
        if gcloud_not_found(res):
            return None
        raise _gcloud_op_error("describe", spec, res)

    def _reconcile_existing(self, spec: FirewallRuleSpec, raw: JsonObject) -> None:
        current_src, disabled = _validate_managed_rule(raw, spec)
        if current_src == spec.source_range and not disabled:
            return
        if (res := self.runner(spec.update_args())).returncode != 0:
            raise _gcloud_op_error("update", spec, res)


@dataclass(frozen=True, slots=True)
class ManagedIngressRule:
    name: str
    network: FirewallNetworkReference
    network_tag: str
    port: int
    source_range: str

    @property
    def description(self) -> str:
        return f"{_INGRESS_DESCRIPTION_PREFIX}:{self.network_tag}"


def list_managed_ingress_rules(
    *, project: str, runner: GcloudCommandRunner = _gcloud_runner
) -> tuple[ManagedIngressRule, ...]:
    _validate_project_id(project, field_name="project")
    decoded = gcloud_list_json(
        runner,
        (
            "compute",
            "firewall-rules",
            "list",
            "--project",
            project,
            f"--filter=description~^{_INGRESS_DESCRIPTION_PREFIX}",
            "--format=json",
        ),
        error_cls=GcloudFirewallRuleError,
        label="managed firewall rule listing",
        failed_prefix="could not list managed native worker firewall rules",
    )
    return tuple(
        sorted(
            (r for raw in decoded if is_json_object(raw) and (r := _parse_managed_rule(raw)) is not None),
            key=lambda r: r.name,
        )
    )


def release_managed_ingress_rule(*, project: str, rule_name: str, runner: GcloudCommandRunner = _gcloud_runner) -> None:
    _validate_project_id(project, field_name="project")
    desc = runner(("compute", "firewall-rules", "describe", rule_name, "--project", project, "--format=json"))
    if desc.returncode != 0:
        if gcloud_not_found(desc):
            return
        raise GcloudFirewallRuleError(
            f"could not describe firewall rule {rule_name!r}: "
            f"{gcloud_failed_detail(desc, f'exit status {desc.returncode}')}"
        )
    raw = decode_json_object(desc.stdout, error_cls=GcloudFirewallRuleError, label=f"firewall rule {rule_name!r}")
    if _parse_managed_rule(raw) is None:
        raise FirewallRuleConflictError(
            f"firewall rule {rule_name!r} is not owned by this Eyvan runtime; refusing to delete it"
        )
    deleted = runner(("compute", "firewall-rules", "delete", rule_name, "--project", project, "--quiet"))
    if deleted.returncode != 0 and not gcloud_not_found(deleted):
        raise GcloudFirewallRuleError(
            f"could not delete managed firewall rule {rule_name!r}: "
            f"{gcloud_failed_detail(deleted, f'exit status {deleted.returncode}')}"
        )


def _parse_managed_rule(raw: JsonObject) -> ManagedIngressRule | None:
    marker = f"{_INGRESS_DESCRIPTION_PREFIX}:"
    desc = raw.get("description")
    name = raw.get("name")
    net_val = raw.get("network")
    if not (isinstance(desc, str) and desc.startswith(marker) and raw.get("direction") == "INGRESS"):
        return None
    tag = desc[len(marker) :]
    allowed = raw.get("allowed")
    sources = raw.get("sourceRanges")
    if (
        _NETWORK_NAME_RE.fullmatch(tag) is None
        or not isinstance(name, str)
        or not name
        or not isinstance(net_val, str)
        or raw.get("targetTags") != [tag]
        or not isinstance(allowed, list)
        or len(allowed) != 1
        or not is_json_object(allowed[0])
        or allowed[0].get("IPProtocol") != "tcp"
        or not isinstance(ports := allowed[0].get("ports"), list)
        or len(ports) != 1
        or not isinstance(sources, list)
        or len(sources) != 1
        or not isinstance(sources[0], str)
    ):
        return None
    try:
        port = int(str(ports[0]))
        network = FirewallNetworkReference.from_gcloud_value(net_val)
    except (ValueError, FirewallRuleConflictError):
        return None
    return ManagedIngressRule(name, network, tag, port, sources[0]) if 1 <= port <= 65535 else None


def normalize_public_ingress_ports(ports: tp.Sequence[int]) -> tuple[int, ...]:
    for p in ports:
        _validate_port(p)
    return tuple(sorted({int(p) for p in ports}))


def public_ingress_ports_from_metadata(metadata: tp.Mapping[str, JsonValue]) -> tuple[int, ...]:
    raw = metadata.get("public_ingress_ports")
    return (
        tuple(sorted({i for i in raw if isinstance(i, int) and not isinstance(i, bool) and 1 <= i <= 65535}))
        if isinstance(raw, list)
        else ()
    )


def ensure_public_ingress_ports(
    ingress: NativeWorkerPublicIngress, *, project: str, network: str | None, ports: tp.Sequence[int]
) -> str:
    if not (unique := tuple(dict.fromkeys(ports))):
        raise NativeWorkerIngressError("native worker ingress requires at least one TCP port")
    if callable(batch := getattr(ingress, "ensure_ports", None)):
        return tp.cast(str, batch(project=project, network=network, ports=unique))
    tag = ""
    for p in unique:
        tag = ingress.ensure(project=project, network=network, port=p)
    return tag


def endpoint_mode_from_metadata(metadata: tp.Mapping[str, JsonValue]) -> NativeWorkerEndpointMode:
    if (val := metadata.get("native_worker_endpoint_mode")) is None:
        return NativeWorkerEndpointMode.PRIVATE
    if not isinstance(val, str):
        raise ValueError("native worker endpoint mode must be a string")
    try:
        return NativeWorkerEndpointMode(val)
    except ValueError as exc:
        raise ValueError(
            f"native worker endpoint mode must be one of: {', '.join(m.value for m in NativeWorkerEndpointMode)}"
        ) from exc


def _validate_project_id(value: str, *, field_name: str) -> None:
    if not isinstance(value, str) or _PROJECT_ID_RE.fullmatch(value) is None:
        raise NativeWorkerIngressError(f"{field_name} must be a valid GCP project ID")


def _validate_network_tag(value: str) -> None:
    if not isinstance(value, str) or _NETWORK_NAME_RE.fullmatch(value) is None:
        raise NativeWorkerIngressError("native worker ingress tag must be a valid GCP network tag")


def _validate_port(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535:
        raise NativeWorkerIngressError("native worker ingress port must be an integer between 1 and 65535")


def _gcloud_op_error(op: str, spec: FirewallRuleSpec, res: subprocess.CompletedProcess[str]) -> GcloudFirewallRuleError:
    detail = gcloud_failed_detail(res, f"gcloud returned exit status {res.returncode}")
    return GcloudFirewallRuleError(f"could not {op} managed native worker firewall rule {spec.rule_name!r}: {detail}")


def _validate_managed_rule(raw: JsonObject, spec: FirewallRuleSpec) -> tuple[ipaddress.IPv4Network, bool]:
    r = spec.rule_name

    def fail(msg: str) -> tp.NoReturn:
        raise FirewallRuleConflictError(f"managed firewall rule {r!r} {msg}")

    if raw.get("description") != spec.description:
        raise FirewallRuleConflictError(f"firewall rule {r!r} is not owned by this Eyvan runtime; refusing to modify it")
    if raw.get("direction") != "INGRESS":
        fail("is not an ingress rule")
    if not isinstance(net_val := raw.get("network"), str):
        fail("has no valid network")
    if FirewallNetworkReference.from_gcloud_value(net_val) != spec.network:
        fail("targets another network")
    prio = raw.get("priority")
    if isinstance(prio, bool) or not isinstance(prio, int) or prio != _FIREWALL_PRIORITY:
        fail("has an unexpected priority")
    if raw.get("targetTags") != [spec.network_tag]:
        fail("has unexpected target tags")
    allowed = raw.get("allowed")
    if not isinstance(allowed, list) or len(allowed) != 1 or not is_json_object(allowed[0]):
        fail("has unexpected allow rules")
    if allowed[0].get("IPProtocol") != "tcp" or allowed[0].get("ports") != [str(spec.port)]:
        fail(f"is not limited to TCP {spec.port}")
    sources = raw.get("sourceRanges")
    if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], str):
        fail("has unexpected source ranges")
    try:
        src = ipaddress.ip_network(sources[0], strict=True)
    except ValueError as exc:
        raise FirewallRuleConflictError(f"managed firewall rule {r!r} has an invalid source range") from exc
    if not isinstance(src, ipaddress.IPv4Network) or src.prefixlen != 32:
        fail("is not limited to one IPv4 /32")
    if not isinstance(disabled := raw.get("disabled", False), bool):
        fail("has an invalid disabled state")
    return src, disabled


__all__ = (
    "FirewallNetworkReference",
    "FirewallRuleConflictError",
    "GcloudCommandRunner",
    "GcloudFirewallRuleError",
    "GcloudNativeWorkerPublicIngress",
    "HttpPublicIpv4Resolver",
    "ManagedIngressRule",
    "NativeWorkerEndpointMode",
    "NativeWorkerIngressError",
    "NativeWorkerPublicIngress",
    "PublicIpv4ResolutionError",
    "PublicIpv4Resolver",
    "endpoint_mode_from_metadata",
    "ensure_public_ingress_ports",
    "list_managed_ingress_rules",
    "normalize_public_ingress_ports",
    "public_ingress_ports_from_metadata",
    "release_managed_ingress_rule",
)
