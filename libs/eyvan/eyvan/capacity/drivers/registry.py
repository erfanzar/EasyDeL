# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Registry of built-in and opt-in out-of-tree capacity backends."""

from __future__ import annotations

import logging
import os
import typing as tp
from dataclasses import dataclass

from eyvan._internal.compat import StrEnum
from eyvan.capacity.drivers.base import CapacityDriver, CapacityProviderPlugin

if tp.TYPE_CHECKING:
    from eyvan.capacity.fleet_state import FleetStateStore
    from eyvan.config import EyvanSettings

logger = logging.getLogger(__name__)

CapacityBackendFactory = tp.Callable[..., CapacityDriver]
CAPACITY_PROVIDER_ENTRY_POINT_GROUP = "eyvan.capacity_providers"
CAPACITY_PROVIDER_ABI_VERSION = "1.0"
CAPACITY_PROVIDER_PLUGIN_ENV = "EYVAN_CAPACITY_PROVIDER_PLUGINS"
_GCP_SETTING_KWARGS = (
    "execution_backend",
    "native_worker_port",
    "native_worker_package",
    "native_worker_package_sha256",
    "native_worker_package_generation",
    "native_worker_wheelhouse",
    "native_worker_wheelhouse_sha256",
    "native_worker_wheelhouse_generation",
    "native_worker_state_dir",
)


class ProviderPluginRefusal(StrEnum):
    IMPORT = "import"
    ABI_VERSION = "abi_version"
    CONTRACT = "contract"
    CONFLICT = "conflict"


class CapacityProviderPluginError(RuntimeError):
    def __init__(self, message: str, *, refusal: ProviderPluginRefusal) -> None:
        self.refusal = refusal
        super().__init__(message)


@dataclass(frozen=True, slots=True, order=True)
class ProviderAbiVersion:
    major: int
    minor: int

    @classmethod
    def parse(cls, value: object) -> ProviderAbiVersion:
        if not isinstance(value, str):
            raise CapacityProviderPluginError(
                f"capacity provider abi_version must be a 'MAJOR.MINOR' string, got {type(value).__name__}",
                refusal=ProviderPluginRefusal.CONTRACT,
            )
        parts = value.strip().split(".")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise CapacityProviderPluginError(
                f"capacity provider abi_version {value!r} is not a 'MAJOR.MINOR' version",
                refusal=ProviderPluginRefusal.CONTRACT,
            )
        return cls(major=int(parts[0]), minor=int(parts[1]))

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}"

    def refusal_against(self, host: ProviderAbiVersion) -> str | None:
        if self.major != host.major:
            return (
                f"provider targets capacity ABI {self} but this Eyvan implements {host}; "
                "a major version difference withdraws or changes a guarantee, so it is refused"
            )
        if self.minor > host.minor:
            return (
                f"provider targets capacity ABI {self} but this Eyvan implements {host}; "
                "the provider requires guarantees this build does not make yet"
            )
        return None


HOST_PROVIDER_ABI = ProviderAbiVersion.parse(CAPACITY_PROVIDER_ABI_VERSION)


@dataclass(frozen=True, slots=True)
class ProviderPluginFailure:
    name: str
    value: str
    refusal: ProviderPluginRefusal
    reason: str

    def describe(self) -> str:
        return f"{self.name} ({self.value}) refused [{self.refusal.value}]: {self.reason}"


@dataclass(frozen=True, slots=True)
class LoadedProviderPlugin:
    name: str
    value: str
    abi_version: ProviderAbiVersion
    backend_names: tuple[str, ...]
    plugin: CapacityProviderPlugin


@dataclass(frozen=True, slots=True)
class ProviderPluginDiscovery:
    plugins: tuple[LoadedProviderPlugin, ...] = ()
    failures: tuple[ProviderPluginFailure, ...] = ()

    def require(self) -> None:
        if self.failures:
            detail = "; ".join(f.describe() for f in self.failures)
            raise CapacityProviderPluginError(
                f"{len(self.failures)} capacity provider plugin(s) were refused: {detail}",
                refusal=self.failures[0].refusal,
            )


def _normalize(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _builtin_factory(name: str, *, state: FleetStateStore, settings: EyvanSettings) -> CapacityDriver:
    if name == "local":
        from eyvan.capacity.drivers.local import LocalCapacityDriver

        return LocalCapacityDriver(state)
    if name == "colab":
        from eyvan.capacity.drivers.colab import ColabCapacityDriver

        return ColabCapacityDriver(state)
    if name == "manual":
        from eyvan.capacity.drivers.manual import ManualCapacityDriver

        return ManualCapacityDriver(state, native_worker_port=settings.native_worker_port)
    if name == "onprem-ssh":
        from eyvan.capacity.drivers.onprem_ssh import OnPremSshCapacityDriver

        return OnPremSshCapacityDriver(
            state,
            native_worker_port=settings.native_worker_port,
            native_worker_state_dir=settings.native_worker_state_dir,
        )
    if name in {"kubernetes", "k8s"}:
        from eyvan.capacity.drivers.kubernetes import KubernetesCapacityDriver
        from eyvan.capacity.providers.kubernetes.api import KubernetesApi

        return KubernetesCapacityDriver(
            state,
            api=KubernetesApi(),
            namespace=settings.kubernetes_namespace,
            image=settings.kubernetes_worker_image,
            shared_secret=settings.native_worker_root_secret,
        )
    if name in {"aws-ec2", "aws"}:
        from eyvan.capacity.drivers.aws import AwsEc2CapacityDriver
        from eyvan.capacity.providers.aws.api import HttpEc2Api
        from eyvan.capacity.providers.aws.signing import AwsCredentials

        if not settings.aws_region:
            raise ValueError("the aws-ec2 capacity backend requires EYVAN_AWS_REGION")
        if not (settings.aws_access_key_id and settings.aws_secret_access_key):
            raise ValueError(
                "the aws-ec2 capacity backend requires EYVAN_AWS_ACCESS_KEY_ID and EYVAN_AWS_SECRET_ACCESS_KEY. "
                "Instance-role credentials are not read yet, so a plane relying on one must supply them explicitly"
            )
        return AwsEc2CapacityDriver(
            state,
            api=HttpEc2Api(
                region=settings.aws_region,
                credentials=AwsCredentials(
                    access_key_id=settings.aws_access_key_id,
                    secret_access_key=settings.aws_secret_access_key,
                    session_token=settings.aws_session_token or None,
                ),
            ),
        )
    if name in {"azure-vm", "azure"}:
        from eyvan.capacity.drivers.azure import AzureVmCapacityDriver
        from eyvan.capacity.providers.azure.api import HttpAzureApi

        missing = [
            var
            for var, val in (
                ("EYVAN_AZURE_SUBSCRIPTION_ID", settings.azure_subscription_id),
                ("EYVAN_AZURE_RESOURCE_GROUP", settings.azure_resource_group),
                ("EYVAN_AZURE_LOCATION", settings.azure_location),
                ("EYVAN_AZURE_ACCESS_TOKEN", settings.azure_access_token),
            )
            if not val
        ]
        if missing:
            raise ValueError(f"the azure-vm capacity backend requires {', '.join(missing)}")
        return AzureVmCapacityDriver(
            state,
            api=HttpAzureApi(
                subscription_id=settings.azure_subscription_id,
                resource_group=settings.azure_resource_group,
                location=settings.azure_location,
                token=lambda: settings.azure_access_token,
            ),
            location=settings.azure_location,
        )
    return _gcp_factory(name, state=state, settings=settings)


def _gcp_factory(mode: str, *, state: FleetStateStore, settings: EyvanSettings) -> CapacityDriver:
    from eyvan.capacity.drivers.gcp import GcpCapacityDriver
    from eyvan.capacity.providers.gcp.native_worker_ingress import GcloudNativeWorkerPublicIngress

    ingress = (
        GcloudNativeWorkerPublicIngress(network_tag=settings.native_worker_public_ingress_tag)
        if settings.native_worker_public_ingress_tag is not None
        else None
    )
    return GcpCapacityDriver(
        state,
        mode=mode,
        native_worker_shared_secret=settings.native_worker_root_secret,
        native_worker_artifact_root_uri=settings.native_worker_artifact_root_uri,
        native_worker_public_ingress=ingress,
        **{k: getattr(settings, k) for k in _GCP_SETTING_KWARGS},
    )


class ProviderEntryPoint(tp.Protocol):
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> str: ...
    def load(self) -> object: ...


def _advertised_entry_points() -> tuple[ProviderEntryPoint, ...]:
    from importlib.metadata import entry_points

    return tuple(entry_points(group=CAPACITY_PROVIDER_ENTRY_POINT_GROUP))


def _plugin_backend_names(plugin: object) -> tuple[str, ...]:
    declared = getattr(plugin, "backend_names", None)
    if isinstance(declared, str) or not isinstance(declared, tp.Sequence):
        raise CapacityProviderPluginError(
            "capacity provider backend_names must be a sequence of names, not a bare string",
            refusal=ProviderPluginRefusal.CONTRACT,
        )
    names: list[str] = []
    for entry in declared:
        if not isinstance(entry, str) or not (norm := _normalize(entry)):
            raise CapacityProviderPluginError(
                "every capacity provider backend name must be a non-empty string",
                refusal=ProviderPluginRefusal.CONTRACT,
            )
        names.append(norm)
    if not names:
        raise CapacityProviderPluginError(
            "a capacity provider plugin must declare at least one backend name", refusal=ProviderPluginRefusal.CONTRACT
        )
    if len(set(names)) != len(names):
        raise CapacityProviderPluginError(
            "a capacity provider plugin declared the same backend name twice", refusal=ProviderPluginRefusal.CONTRACT
        )
    return tuple(names)


def validate_provider_plugin(
    plugin: object, *, name: str = "", value: str = "", host: ProviderAbiVersion = HOST_PROVIDER_ABI
) -> LoadedProviderPlugin:
    if (declared := getattr(plugin, "abi_version", None)) is None:
        raise CapacityProviderPluginError(
            "a capacity provider plugin must declare abi_version", refusal=ProviderPluginRefusal.CONTRACT
        )
    version = ProviderAbiVersion.parse(declared)
    if (refusal := version.refusal_against(host)) is not None:
        raise CapacityProviderPluginError(refusal, refusal=ProviderPluginRefusal.ABI_VERSION)
    names = _plugin_backend_names(plugin)
    if not callable(getattr(plugin, "create", None)):
        raise CapacityProviderPluginError(
            "a capacity provider plugin must expose a callable create(name, *, state, settings)",
            refusal=ProviderPluginRefusal.CONTRACT,
        )
    return LoadedProviderPlugin(
        name=name or getattr(plugin, "__name__", "") or type(plugin).__name__,
        value=value,
        abi_version=version,
        backend_names=names,
        plugin=tp.cast(CapacityProviderPlugin, plugin),
    )


def discover_provider_plugins(
    *,
    allowlist: str | tp.Iterable[str] | None,
    entry_points: tp.Sequence[ProviderEntryPoint] | None = None,
    reserved_names: tp.Container[str] = (),
    host: ProviderAbiVersion = HOST_PROVIDER_ABI,
) -> ProviderPluginDiscovery:
    if allowlist is None:
        return ProviderPluginDiscovery()
    tokens = {n.strip() for n in (allowlist.split(",") if isinstance(allowlist, str) else allowlist) if n.strip()}
    trusted = frozenset(tokens - {"*"})
    trust_all = "*" in tokens
    if not trusted and not trust_all:
        return ProviderPluginDiscovery()
    advertised = _advertised_entry_points() if entry_points is None else tuple(entry_points)
    candidates = sorted((e for e in advertised if trust_all or e.name in trusted), key=lambda e: (e.name, e.value))
    plugins: list[LoadedProviderPlugin] = []
    failures: list[ProviderPluginFailure] = []
    claimed: dict[str, str] = {}
    for entry in candidates:
        try:
            resolved = entry.load()
        except BaseException as exc:
            reason = f"{type(exc).__name__}: {exc}"
            failures.append(ProviderPluginFailure(entry.name, entry.value, ProviderPluginRefusal.IMPORT, reason))
            logger.error("capacity provider plugin %r failed to import: %s", entry.name, reason)
            continue
        try:
            accepted = validate_provider_plugin(resolved, name=entry.name, value=entry.value, host=host)
        except CapacityProviderPluginError as exc:
            failures.append(ProviderPluginFailure(entry.name, entry.value, exc.refusal, str(exc)))
            logger.error("capacity provider plugin %r was refused: %s", entry.name, exc)
            continue
        if conflicts := [n for n in accepted.backend_names if n in reserved_names or n in claimed]:
            reason = f"backend name(s) {', '.join(sorted(conflicts))} are already served"
            failures.append(ProviderPluginFailure(entry.name, entry.value, ProviderPluginRefusal.CONFLICT, reason))
            logger.error("capacity provider plugin %r was refused: %s", entry.name, reason)
            continue
        for bname in accepted.backend_names:
            claimed[bname] = entry.name
        plugins.append(accepted)
    for name in sorted(trusted - {e.name for e in candidates}):
        reason = (
            f"no distribution advertises {name!r} under the {CAPACITY_PROVIDER_ENTRY_POINT_GROUP!r} entry-point group"
        )
        failures.append(ProviderPluginFailure(name, "", ProviderPluginRefusal.IMPORT, reason))
        logger.error("capacity provider plugin %r is trusted but not installed", name)
    return ProviderPluginDiscovery(plugins=tuple(plugins), failures=tuple(failures))


class CapacityBackendRegistry:
    """Name-to-factory registry for built-in and plugin capacity backends."""

    def __init__(self) -> None:
        self._factories: dict[str, CapacityBackendFactory] = {}
        self._plugins: dict[str, LoadedProviderPlugin] = {}
        self._discovery: ProviderPluginDiscovery | None = None
        self._discovered_allowlist: str | None = None

    def register(self, name: str, factory: CapacityBackendFactory, *, replace: bool = False) -> None:
        if not (key := _normalize(name)):
            raise ValueError("capacity backend name must be non-empty")
        if not replace and key in self._factories:
            raise ValueError(f"capacity backend {key!r} is already registered")
        self._factories[key] = factory

    def load_plugins(
        self,
        *,
        allowlist: str | tp.Iterable[str] | None,
        entry_points: tp.Sequence[ProviderEntryPoint] | None = None,
        host: ProviderAbiVersion = HOST_PROVIDER_ABI,
    ) -> ProviderPluginDiscovery:
        discovery = discover_provider_plugins(
            allowlist=allowlist, entry_points=entry_points, reserved_names=frozenset(self._factories), host=host
        )
        self._plugins = {n: p for p in discovery.plugins for n in p.backend_names}
        self._discovery = discovery
        return discovery

    def plugin_discovery(self) -> ProviderPluginDiscovery:
        return self._discovery or ProviderPluginDiscovery()

    def _resolve_plugins(self) -> ProviderPluginDiscovery:
        if not (allowlist := os.getenv(CAPACITY_PROVIDER_PLUGIN_ENV, "").strip()):
            return self.plugin_discovery()
        if self._discovery is None or self._discovered_allowlist != allowlist:
            self._discovered_allowlist = allowlist
            return self.load_plugins(allowlist=allowlist)
        return self._discovery

    def create(self, name: str, *, state: FleetStateStore, settings: EyvanSettings) -> CapacityDriver:
        key = _normalize(name)
        if (factory := self._factories.get(key)) is not None:
            return factory(key, state=state, settings=settings)
        discovery = self._resolve_plugins()
        if (plugin := self._plugins.get(key)) is not None:
            return plugin.plugin.create(key, state=state, settings=settings)
        msg = f"unknown Eyvan capacity backend {name!r}; choose one of: {', '.join(self.names())}"
        if discovery.failures:
            detail = "; ".join(f.describe() for f in discovery.failures)
            msg = f"{msg}. {len(discovery.failures)} provider plugin(s) were refused: {detail}"
        raise ValueError(msg)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted({*self._factories, *self._plugins}))


DEFAULT_CAPACITY_BACKENDS = CapacityBackendRegistry()
for _name in (
    "local",
    "colab",
    "manual",
    "gcp",
    "gcp-tpu",
    "gcp-attach",
    "gcp-compute",
    "kubernetes",
    "k8s",
    "onprem-ssh",
    "aws-ec2",
    "aws",
    "azure-vm",
    "azure",
):
    DEFAULT_CAPACITY_BACKENDS.register(_name, _builtin_factory)


__all__ = (
    "CAPACITY_PROVIDER_ABI_VERSION",
    "CAPACITY_PROVIDER_ENTRY_POINT_GROUP",
    "CAPACITY_PROVIDER_PLUGIN_ENV",
    "DEFAULT_CAPACITY_BACKENDS",
    "HOST_PROVIDER_ABI",
    "CapacityBackendFactory",
    "CapacityBackendRegistry",
    "CapacityProviderPluginError",
    "LoadedProviderPlugin",
    "ProviderAbiVersion",
    "ProviderEntryPoint",
    "ProviderPluginDiscovery",
    "ProviderPluginFailure",
    "ProviderPluginRefusal",
    "discover_provider_plugins",
    "validate_provider_plugin",
)
