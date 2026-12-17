# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Backend-neutral execution-driver selection and caching."""

from __future__ import annotations

import hashlib
import logging
import os
import typing as tp
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from urllib.parse import urlparse

from eyvan._internal.json_types import JsonObject, JsonValue, is_json_object
from eyvan._internal.network import format_http_ip_endpoint
from eyvan.capacity.drivers.base import (
    CellAccelerator,
    CellObservation,
    ExecutionDriver,
    MutationContext,
    UnsupportedCapabilityError,
    canonical_execution_backend,
    read_cell_accelerator,
)
from eyvan.identity.mtls import MutualTlsConfigurationError, MutualTlsFiles, client_ssl_context
from eyvan.worker.distributed_environment import DEFAULT_GPU_RANK_LAYOUT, GpuRankLayout, gpu_rank_placement_error
from eyvan.worker.runtime._multihost_site import DEFAULT_GANG_INITIALIZATION, GangInitializationPolicy
from eyvan.worker.runtime._runtime_common import is_strict_int
from eyvan.worker.runtime.log_records import LogPage

ExecutorFactory = tp.Callable[..., ExecutionDriver]
logger = logging.getLogger(__name__)
GPU_RANK_LAYOUT_ENV = "EYVAN_GPU_RANK_LAYOUT"


def gpu_rank_layout_from_environment(environment: tp.Mapping[str, str] | None = None) -> GpuRankLayout:
    """Read and validate the agent's configured GPU rank layout."""
    raw = (os.environ if environment is None else environment).get(GPU_RANK_LAYOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_GPU_RANK_LAYOUT
    try:
        return GpuRankLayout(raw)
    except ValueError:
        choices = ", ".join(layout.value for layout in GpuRankLayout)
        raise ValueError(f"{GPU_RANK_LAYOUT_ENV} must be one of: {choices}; got {raw!r}") from None


def _uses_gce_tpu_cluster_detection(observation: CellObservation) -> bool:
    if (raw_config := observation.metadata.get("tpu_config")) is None:
        return False
    if not is_json_object(raw_config):
        raise ValueError("eyvan-native execution observation has invalid TPU provider configuration")
    node_count = raw_config.get("node_count", 1)
    if not is_strict_int(node_count) or node_count < 1:
        raise ValueError("eyvan-native execution observation has an invalid TPU node count")
    return True


@tp.runtime_checkable
class IntrospectableExecutionDriver(tp.Protocol):
    def process_status(self, remote_id: str) -> JsonObject: ...


@tp.runtime_checkable
class StructuredLogExecutionDriver(tp.Protocol):
    def log_page(self, remote_id: str, *, after: str = "", limit: int = 200) -> LogPage: ...


@tp.runtime_checkable
class ExecCapableExecutionDriver(tp.Protocol):
    def exec_in_workload(self, remote_id: str, command: tp.Sequence[str], *, timeout_s: float) -> JsonObject: ...


@tp.runtime_checkable
class RankedExecCapableExecutionDriver(tp.Protocol):
    def exec_in_workload_rank(
        self, remote_id: str, command: tp.Sequence[str], *, timeout_s: float, runtime_rank: int
    ) -> JsonObject: ...


@dataclass(frozen=True, slots=True)
class NativeGangCell:
    """One cell selected for a native multi-cell workload group."""

    cell_id: str
    observation: CellObservation
    context: MutationContext

    def __post_init__(self) -> None:
        if not isinstance(self.cell_id, str) or not self.cell_id.strip():
            raise ValueError("native gang cell ID must be non-empty and trimmed")
        if self.observation.cell_id != self.cell_id:
            raise ValueError("native gang observation does not belong to its declared cell")


def _worker_endpoints(value: JsonValue, *, field_name: str, require_trimmed: bool, allow_empty: bool) -> tuple[str, ...]:
    bad = ValueError(f"{field_name} has invalid worker endpoints")
    if not isinstance(value, (list, tuple)):
        raise bad
    if any(not isinstance(ep, str) or not ep.strip() or (require_trimmed and ep != ep.strip()) for ep in value):
        raise bad
    endpoints = tuple(tp.cast(str, ep).strip() for ep in value)
    if (not endpoints and not allow_empty) or len(endpoints) != len(set(endpoints)):
        raise bad
    return endpoints


def _native_local_factory(
    *, endpoint: str | None = None, state_dir: str | os.PathLike[str] | None = None, token: str | None = None
) -> ExecutionDriver:
    del token
    if endpoint not in {None, "", "local"}:
        raise ValueError("native-local execution does not accept a remote endpoint")
    from eyvan.worker.runtime.local_process import LocalProcessExecutor

    return LocalProcessExecutor(state_dir=state_dir)


def _eyvan_native_factory(
    *,
    endpoint: str | None = None,
    state_dir: str | os.PathLike[str] | None = None,
    token: str | None = None,
    mtls: MutualTlsFiles | None = None,
) -> ExecutionDriver:
    del state_dir
    if endpoint is None or not endpoint.strip():
        raise ValueError("eyvan-native execution requires a native worker endpoint")
    if not isinstance(token, str) or not token.strip():
        raise ValueError("eyvan-native execution requires a native worker bearer secret")
    from eyvan.worker.runtime.native_remote import NativeRemoteExecutor

    return NativeRemoteExecutor(endpoint, secret=token, **({"mtls": mtls} if mtls is not None else {}))


def _colab_cli_factory(
    *,
    endpoint: str | None = None,
    state_dir: str | os.PathLike[str] | None = None,
    token: str | None = None,
) -> ExecutionDriver:
    del token
    if endpoint is None or not endpoint.strip():
        raise ValueError("colab-cli execution requires a colab://<session> endpoint")
    from eyvan.worker.runtime.colab import ColabExecutionDriver

    return ColabExecutionDriver(endpoint, state_dir=state_dir)


def _retired_ray_jobs_factory(
    *, endpoint: str | None = None, state_dir: str | os.PathLike[str] | None = None, token: str | None = None
) -> ExecutionDriver:
    del endpoint, state_dir, token
    raise RuntimeError(
        "the ray-jobs execution backend has been removed; Eyvan runs workloads natively -- "
        "resubmit with required_executor='eyvan-native' (or 'native-local' for a single host)"
    )


class ExecutionRuntimeRegistry:
    """Registry of execution-driver factories keyed by canonical backend name."""

    def __init__(self) -> None:
        self._factories: dict[str, ExecutorFactory] = {}
        self._lock = RLock()

    def register(self, name: str, factory: ExecutorFactory, *, replace: bool = False) -> None:
        if not (normalized := canonical_execution_backend(name)):
            raise ValueError("execution backend name must be non-empty")
        with self._lock:
            if normalized in self._factories and not replace:
                raise ValueError(f"execution backend {normalized!r} is already registered")
            self._factories[normalized] = factory

    def create(
        self,
        name: str,
        *,
        endpoint: str | None = None,
        state_dir: str | os.PathLike[str] | None = None,
        token: str | None = None,
        mtls: MutualTlsFiles | None = None,
    ) -> ExecutionDriver:
        with self._lock:
            factory = self._factories.get(canonical_execution_backend(name))
        if factory is None:
            raise ValueError(f"unknown execution backend {name!r}; available backends: {', '.join(self.names())}")
        kwargs: dict[str, tp.Any] = {"endpoint": endpoint, "state_dir": state_dir}
        if token is not None:
            kwargs["token"] = token
        if factory is _eyvan_native_factory and mtls is not None:
            kwargs["mtls"] = mtls
        return factory(**kwargs)

    def names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._factories))


DEFAULT_EXECUTION_RUNTIMES = ExecutionRuntimeRegistry()
DEFAULT_EXECUTION_RUNTIMES.register("native-local", _native_local_factory)
DEFAULT_EXECUTION_RUNTIMES.register("eyvan-native", _eyvan_native_factory)
DEFAULT_EXECUTION_RUNTIMES.register("colab-cli", _colab_cli_factory)
DEFAULT_EXECUTION_RUNTIMES.register("ray-jobs", _retired_ray_jobs_factory)


class ExecutionDriverResolver:
    """Resolve and cache execution drivers for one cell-agent process."""

    def __init__(
        self,
        backend: str = "eyvan-native",
        *,
        registry: ExecutionRuntimeRegistry | None = None,
        state_dir: str | os.PathLike[str] | None = None,
        native_worker_port: int = 8100,
        native_worker_token: str | None = None,
        gang_initialization: GangInitializationPolicy = DEFAULT_GANG_INITIALIZATION,
        gpu_rank_layout: GpuRankLayout | None = None,
        mtls: MutualTlsFiles | None = None,
    ) -> None:
        if native_worker_port <= 0 or native_worker_port > 65535:
            raise ValueError("native worker port must be between 1 and 65535")
        if not isinstance(gang_initialization, GangInitializationPolicy):
            raise TypeError("gang initialization must be a GangInitializationPolicy")
        gpu_rank_layout = gpu_rank_layout_from_environment() if gpu_rank_layout is None else gpu_rank_layout
        if not isinstance(gpu_rank_layout, GpuRankLayout):
            raise TypeError("gpu rank layout must be a GpuRankLayout")
        self.backend = canonical_execution_backend(backend)
        if mtls is not None and self.backend == "eyvan-native":
            if not mtls.has_trust_anchor:
                raise MutualTlsConfigurationError("a mutual TLS client requires a trust bundle to verify its server")
            if not mtls.has_identity:
                raise MutualTlsConfigurationError("a mutual TLS client requires a certificate and private key")
            client_ssl_context(mtls)
        if self.backend == "eyvan-native" and (
            not isinstance(native_worker_token, str) or not native_worker_token.strip()
        ):
            raise ValueError("eyvan-native execution requires EYVAN_NATIVE_WORKER_ROOT_SECRET")
        self.registry = registry or DEFAULT_EXECUTION_RUNTIMES
        if self.backend not in self.registry.names():
            raise ValueError(
                f"unknown execution backend {backend!r}; available backends: {', '.join(self.registry.names())}"
            )
        self.state_dir = Path(state_dir).expanduser() if state_dir is not None else None
        self.native_worker_port = native_worker_port
        self.native_worker_token = native_worker_token
        self.mtls = mtls
        self.gang_initialization = gang_initialization
        self.gpu_rank_layout = gpu_rank_layout
        self._drivers: dict[tuple[str, ...], ExecutionDriver] = {}
        self._lock = RLock()

    @staticmethod
    def _close_driver(driver: ExecutionDriver) -> None:
        if callable(close_fn := getattr(driver, "close", None)):
            try:
                close_fn()
            except Exception:
                logger.warning("failed to close an Eyvan execution driver", exc_info=True)

    def close_cell(self, cell_id: str) -> None:
        with self._lock:
            stale = [self._drivers.pop(k) for k in [k for k in self._drivers if k[1] == cell_id]]
        for d in stale:
            self._close_driver(d)

    def close(self) -> None:
        with self._lock:
            drivers = list(self._drivers.values())
            self._drivers = {}
        for d in drivers:
            self._close_driver(d)

    def resolve(self, cell_id: str, observation: CellObservation) -> ExecutionDriver:
        if not cell_id or cell_id != cell_id.strip():
            raise ValueError("cell ID must be non-empty and trimmed")
        if observation.cell_id != cell_id:
            raise ValueError(
                f"execution observation belongs to cell {observation.cell_id!r}, not requested cell {cell_id!r}"
            )
        endpoint = observation.execution_endpoint
        if (
            self.backend == "eyvan-native"
            and not endpoint
            and isinstance(head_ip := observation.metadata.get("head_ip"), str)
            and head_ip.strip()
        ):
            try:
                endpoint = format_http_ip_endpoint(head_ip, self.native_worker_port)
            except ValueError as exc:
                raise ValueError("eyvan-native execution observation has an invalid head IP address") from exc
        token = None
        native_endpoints = ()
        if self.backend == "eyvan-native":
            token = self._native_worker_token(observation)
            if (raw_eps := observation.metadata.get("native_worker_endpoints")) is not None:
                native_endpoints = _worker_endpoints(
                    raw_eps, field_name="eyvan-native execution observation", require_trimmed=False, allow_empty=True
                )
        token_fp = hashlib.sha256(token.encode()).hexdigest()[:24] if token is not None else ""
        gce_tpu = self.backend == "eyvan-native" and _uses_gce_tpu_cluster_detection(observation)
        ep_head = "\x1f".join(native_endpoints) if len(native_endpoints) > 1 else str(endpoint or "")
        ep_fp = f"{ep_head}\x1e{int(gce_tpu)}"
        key = (self.backend, cell_id, ep_fp, token_fp)
        with self._lock:
            if (driver := self._drivers.get(key)) is None:
                state_dir = (
                    self.state_dir / "executions" / hashlib.sha256(cell_id.encode()).hexdigest()[:24]
                    if (self.state_dir is not None and self.backend in {"native-local", "colab-cli"})
                    else self.state_dir
                )
                if self.backend == "colab-cli":
                    from eyvan.capacity.providers.colab.types import COLAB_AUTH_MODES, ColabAuthMode
                    from eyvan.worker.runtime.colab import ColabExecutionDriver

                    if endpoint is None or not endpoint.strip():
                        raise ValueError("colab-cli execution requires a colab://<session> endpoint")
                    raw_auth = observation.metadata.get("colab_auth")
                    colab_auth: ColabAuthMode = (
                        tp.cast(ColabAuthMode, raw_auth)
                        if isinstance(raw_auth, str) and raw_auth in COLAB_AUTH_MODES
                        else "oauth2"
                    )
                    raw_bin = observation.metadata.get("colab_bin")
                    colab_bin = raw_bin.strip() if isinstance(raw_bin, str) and raw_bin.strip() else None
                    raw_colab_dir = observation.metadata.get("colab_state_dir")
                    colab_state_dir = (
                        raw_colab_dir.strip() if isinstance(raw_colab_dir, str) and raw_colab_dir.strip() else None
                    )
                    driver = ColabExecutionDriver(
                        endpoint,
                        state_dir=state_dir,
                        colab_bin=colab_bin,
                        auth=colab_auth,
                        colab_state_dir=colab_state_dir,
                    )
                elif self.backend == "eyvan-native" and len(native_endpoints) > 1:
                    from eyvan.worker.runtime.native_slice import JaxClusterDetectionMode, NativeSliceExecutor

                    assert token is not None
                    driver = NativeSliceExecutor(
                        native_endpoints,
                        secret=token,
                        jax_cluster_detection=JaxClusterDetectionMode.GCE_TPU
                        if gce_tpu
                        else JaxClusterDetectionMode.EXPLICIT,
                        initialization=self.gang_initialization,
                        **({"mtls": self.mtls} if self.mtls is not None else {}),
                    )
                else:
                    driver = self.registry.create(
                        self.backend,
                        endpoint=endpoint,
                        state_dir=state_dir,
                        token=token,
                        **({"mtls": self.mtls} if self.mtls is not None else {}),
                    )
                self._drivers[key] = driver
            stale = [self._drivers.pop(k) for k in [k for k in self._drivers if k[1] == cell_id and k != key]]
        for d in stale:
            self._close_driver(d)
        return driver

    def resolve_gang(self, cells: tp.Sequence[NativeGangCell]):
        if self.backend != "eyvan-native":
            raise UnsupportedCapabilityError(
                f"execution backend {self.backend!r} does not support native multi-cell gangs"
            )
        ordered = tuple(sorted(cells, key=lambda c: c.cell_id))
        if len(ordered) < 2:
            raise ValueError("native gang execution requires at least two cells")
        if len({c.cell_id for c in ordered}) != len(ordered):
            raise ValueError("native gang execution cell IDs must be unique")

        from eyvan.worker.runtime.native_gang import NativeGangExecutor, NativeGangMember
        from eyvan.worker.runtime.native_slice import JaxClusterDetectionMode

        cell_endpoints: dict[str, tuple[str, ...]] = {}
        for cell in ordered:
            if (raw_eps := cell.observation.metadata.get("native_worker_endpoints")) is None:
                ep = cell.observation.execution_endpoint
                if not isinstance(ep, str) or not ep.strip():
                    raise ValueError(f"native gang cell {cell.cell_id!r} has no execution endpoint")
                cell_endpoints[cell.cell_id] = (ep.strip(),)
            else:
                cell_endpoints[cell.cell_id] = _worker_endpoints(
                    raw_eps, field_name=f"native gang cell {cell.cell_id!r}", require_trimmed=True, allow_empty=False
                )
        accels = self._gang_gpu_accelerators(ordered, cell_endpoints, layout=self.gpu_rank_layout)
        members = [
            NativeGangMember(
                cell.cell_id,
                cell_endpoints[cell.cell_id],
                self._native_worker_token(cell.observation),
                cell.context,
                accels[cell.cell_id].gpu_devices_per_host if cell.cell_id in accels else None,
                accels[cell.cell_id].gpu_model if cell.cell_id in accels else None,
                JaxClusterDetectionMode.GCE_TPU
                if _uses_gce_tpu_cluster_detection(cell.observation)
                else JaxClusterDetectionMode.EXPLICIT,
            )
            for cell in ordered
        ]
        return NativeGangExecutor(
            members,
            initialization=self.gang_initialization,
            gpu_rank_layout=self.gpu_rank_layout,
            **({"mtls": self.mtls} if self.mtls is not None else {}),
        )

    @staticmethod
    def _gang_gpu_accelerators(
        cells: tp.Sequence[NativeGangCell],
        cell_endpoints: tp.Mapping[str, tuple[str, ...]],
        *,
        layout: GpuRankLayout = DEFAULT_GPU_RANK_LAYOUT,
    ) -> dict[str, CellAccelerator]:
        accels = {
            c.cell_id: a
            for c in cells
            if (a := read_cell_accelerator(c.observation.metadata)) is not None and a.gpu_devices_per_host is not None
        }
        if not accels:
            return {}
        if len(accels) != len(cells):
            missing = ", ".join(sorted(c.cell_id for c in cells if c.cell_id not in accels))
            logger.warning(
                "native gang is not GPU-coordinated: %d of %d cells report a catalog GPU shape; cells without one: %s",
                len(accels),
                len(cells),
                missing,
            )
            return {}
        hosts = [urlparse(ep).hostname or "" for c in cells for ep in cell_endpoints[c.cell_id]]
        devs = [tp.cast(int, accels[c.cell_id].gpu_devices_per_host) for c in cells for _ in cell_endpoints[c.cell_id]]
        if not all(hosts):
            logger.warning(
                "native gang is not GPU-coordinated: %d of its %d worker endpoints do not name a host, "
                "so their ranks cannot be placed on one",
                sum(not h for h in hosts),
                len(hosts),
            )
            return {}
        if layout is GpuRankLayout.HOST_LAUNCHER:
            if len(set(hosts)) != len(hosts):
                logger.warning(
                    "native gang is not GPU-coordinated: its %d worker endpoints name %d distinct hosts, "
                    "and the %r GPU rank layout would give two ranks on one host the same devices",
                    len(hosts),
                    len(set(hosts)),
                    layout.value,
                )
                return {}
            return accels
        if (reason := gpu_rank_placement_error(devs, hosts)) is not None:
            logger.warning("native gang is not GPU-coordinated: %s", reason)
            return {}
        return accels

    def _native_worker_token(self, observation: CellObservation) -> str:
        if self.native_worker_token is None:
            raise ValueError("eyvan-native execution requires EYVAN_NATIVE_WORKER_ROOT_SECRET")
        uid = observation.metadata.get("management_uid")
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError("eyvan-native execution observation is missing its management UID")
        gen = observation.metadata.get("provider_generation", 1)
        if not is_strict_int(gen) or gen < 1:
            raise ValueError("eyvan-native execution observation has an invalid provider generation")
        from eyvan.worker.runtime.native_bootstrap import derive_native_worker_token

        if (token := derive_native_worker_token(self.native_worker_token, uid, provider_generation=gen)) is None:
            raise ValueError("eyvan-native execution could not derive a native worker token")
        return token

    def readiness(self, cell_id: str, observation: CellObservation) -> tuple[bool, str]:
        try:
            driver = self.resolve(cell_id, observation)
            health_fn = getattr(driver, "health", None)
            return (
                (True, "execution runtime is ready")
                if (not callable(health_fn) or health_fn())
                else (False, f"{self.backend} execution runtime is not ready")
            )
        except Exception as exc:
            return False, f"{self.backend} execution runtime is not ready: {exc}"


ConfiguredExecutionResolver = ExecutionDriverResolver


def create_execution_driver(
    name: str, *, endpoint: str | None = None, state_dir: str | os.PathLike[str] | None = None, token: str | None = None
) -> ExecutionDriver:
    return DEFAULT_EXECUTION_RUNTIMES.create(name, endpoint=endpoint, state_dir=state_dir, token=token)


def available_execution_drivers() -> tuple[str, ...]:
    return DEFAULT_EXECUTION_RUNTIMES.names()


__all__ = (
    "DEFAULT_EXECUTION_RUNTIMES",
    "GPU_RANK_LAYOUT_ENV",
    "ConfiguredExecutionResolver",
    "ExecutionDriverResolver",
    "ExecutionRuntimeRegistry",
    "NativeGangCell",
    "StructuredLogExecutionDriver",
    "available_execution_drivers",
    "create_execution_driver",
    "gpu_rank_layout_from_environment",
)
