# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Ray-like callable submission primitives backed only by native Eyvan APIs."""

from __future__ import annotations

import functools
import hashlib
import hmac
import importlib
import inspect
import os
import re
import shlex
import sys
import threading
import typing as tp
import uuid
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

from eyvan.sdk.client.jobs import (
    COLAB_GPUS,
    COLAB_TPUS,
    AcceleratorConfig,
    CallableSubmission,
    CallableSubmitter,
    ColabAccelerator,
    ColabConfig,
    CpuConfig,
    EyvanJob,
    EyvanJobError,
    EyvanPlacementError,
    GpuConfig,
    JobBackend,
    JobCompletion,
    ReclaimPolicy,
    SetupScript,
    SetupValue,
    TpuConfig,
    format_reclaim_status,
    is_driver_580_unsupported_gpu,
    normalize_cross_region_transfer_policy,
    placement_error_labels,
    reject_remote_callable_signing_key,
    with_reclaim_options,
)

if tp.TYPE_CHECKING:
    from eyvan._internal.json_types import JsonObject
    from eyvan.artifacts import ArtifactStore
    from eyvan.capacity.intent import CapacityIntent
    from eyvan.capacity.providers.gcp.runtime.profile import GcpNativeRuntimeProfile, GcpNativeRuntimeProfileStore
    from eyvan.capacity.providers.gcp.tpu_discovery import DiscoveredTpu, DiscoveryIndex, DiscoverySnapshot
    from eyvan.records import CapacityClass, CrossRegionTransferPolicy
    from eyvan.sdk.client.easydel_setup import EasyDeLSetup
    from eyvan.sdk.client.endpoint import ControlPlaneEndpoint
    from eyvan.sdk.client.sync import EyvanClient
    from eyvan.sdk.client.transport import EyvanUnavailableError, SyncApiTransport
    from eyvan.server.api.schemas import CapacityPoolResponse

P = tp.ParamSpec("P")
R = tp.TypeVar("R")
R_co = tp.TypeVar("R_co", covariant=True)

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    name: (module, name)
    for module, names in (
        ("eyvan.sdk.client.easydel_setup", ("EasyDeLSetup",)),
        ("eyvan.sdk.client.callables", ("EyvanCallableSubmitter",)),
        ("eyvan.sdk.colab", ("submit_direct_colab_callable",)),
        ("eyvan.sdk.client.transport", ("EyvanHTTPError", "EyvanUnavailableError")),
        ("eyvan.sdk.client.endpoint", ("ControlPlaneEndpoint",)),
        ("eyvan.sdk.client.identity", ("resolve_control_plane_identity",)),
        ("eyvan.artifacts", ("EyvanManagedArtifactStore", "GCSArtifactStore", "artifact_store_from_uri")),
        (
            "eyvan.capacity.providers.gcp.runtime.profile",
            ("GcpNativeRuntimeProfile", "GcpNativeRuntimeProfileError", "GcpNativeRuntimeProfileStore"),
        ),
        (
            "eyvan.capacity.providers.gcp.runtime.supervisor",
            ("ensure_gcp_native_runtime", "runtime_profile_path_for"),
        ),
        (
            "eyvan.sdk.contexts",
            ("DEFAULT_BASE_URL", "DEFAULT_ORG_ID", "DEFAULT_PROJECT_ID", "context_config_path", "get_active_context"),
        ),
        ("eyvan.sdk.node", ("discover_node_context", "discover_node_token_or_warn")),
        ("eyvan.sdk.team_credentials", ("team_token_or_warn",)),
        ("eyvan.server.local.daemon", ("ensure_loopback_control_plane",)),
        ("eyvan.worker.runtime.callables", ("dump_callable",)),
        ("eyvan.worker.runtime.in_job", ("in_job_context",)),
        ("eyvan._internal.workspace", ("WorkspaceError", "build_workspace")),
        ("eyvan._internal.json_types", ("model_json",)),
        ("eyvan.records", ("CapacityClass", "CrossRegionTransferPolicy")),
    )
    for name in names
}


def _attr(name: str) -> tp.Any:
    return getattr(sys.modules[__name__], name)


def __getattr__(name: str) -> tp.Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_LAZY_ATTRS})


@dataclass(frozen=True, slots=True)
class ExecutionContext(tp.Generic[R_co]):
    """Process-wide defaults used by decorated Eyvan callables."""

    fleet: str | None
    org_id: str
    project_id: str
    artifact_store: ArtifactStore
    submitter: CallableSubmitter[R_co] | None = None
    signing_key: bytes | None = field(default=None, repr=False)
    base_url: str | None = None
    auto_connect_tpus: bool = field(default=False, repr=False, compare=False)
    tpu_connector: _ConnectTpu | None = field(default=None, repr=False, compare=False)
    tpu_discovery_index: DiscoveryIndex | None = field(default=None, repr=False, compare=False)


_context: ExecutionContext[tp.NoReturn] | None = None
_context_lock = threading.RLock()


def _optional(value: str | None) -> str | None:
    return (value.strip() if value else "") or None


def _runtime_profile_store(endpoint: ControlPlaneEndpoint) -> GcpNativeRuntimeProfileStore:
    return _attr("GcpNativeRuntimeProfileStore")(_attr("runtime_profile_path_for")(endpoint))


def _configured_gcp_runtime_profile(endpoint: ControlPlaneEndpoint) -> GcpNativeRuntimeProfile | None:
    if not endpoint.is_loopback:
        return None
    try:
        return _runtime_profile_store(endpoint).load()
    except FileNotFoundError:
        return None
    except _attr("GcpNativeRuntimeProfileError") as exc:
        raise RuntimeError(f"Eyvan native GCP runtime profile is invalid: {exc}") from exc


def _prepared_gcp_runtime_profile(
    endpoint: ControlPlaneEndpoint, profile: GcpNativeRuntimeProfile | None
) -> GcpNativeRuntimeProfile | None:
    if profile is None:
        return None
    return _attr("ensure_gcp_native_runtime")(endpoint, profile_path=_runtime_profile_store(endpoint).path).profile


def _ensure_fleet_applied(client: tp.Any, fleet: str | None, cache_dir: Path | None) -> None:
    transport = getattr(client, "_transport", None) if fleet else None
    if transport is None or not fleet:
        return
    applied: tp.Any = None
    try:
        applied = transport.request_checked("GET", f"/api/v1/fleets/{fleet}").json()
    except _attr("EyvanHTTPError") as exc:
        if exc.status_code != 404:
            return
    if applied is not None:
        pools = applied.get("pools") if isinstance(applied, dict) else None
        if not isinstance(pools, list) or any(isinstance(p, dict) and p.get("enabled") for p in pools):
            return

    from eyvan.capacity.autoscale.cache import GeneratedAutoscaleCache
    from eyvan.sdk.commands.fleets import FleetCommandService

    cached = GeneratedAutoscaleCache(cache_dir or Path("~/.eyvan/autoscale").expanduser()).get(fleet)
    if cached is None:
        return
    transport.mutate(
        "PUT",
        f"/api/v1/fleets/{fleet}",
        json=_attr("model_json")(FleetCommandService.apply_request(cached.config)),
        idempotency_key=f"init:{fleet}:{uuid.uuid4().hex}",
    )


def _stderr_note(message: str) -> None:
    print(f"Eyvan: {message}", file=sys.stderr, flush=True)


def _fleet_status_doc(transport: SyncApiTransport, fleet: str) -> tuple[bool | None, JsonObject | None]:
    try:
        resp = transport.request_checked("GET", f"/api/v1/fleets/{fleet}")
    except _attr("EyvanHTTPError") as error:
        return (False, None) if error.status_code == 404 else (None, None)
    except _attr("EyvanUnavailableError"):
        return None, None
    try:
        doc = resp.json()
    except ValueError:
        return None, None
    if not isinstance(doc, dict):
        return None, None
    if isinstance(pools := doc.get("pools"), list) and pools:
        if all(isinstance(p, dict) and p.get("enabled") is False for p in pools):
            return False, doc
    return True, doc


def _attach_node_id(fleet_doc: JsonObject | None) -> str | None:
    if not isinstance(fleet_doc, dict):
        return None
    pools = fleet_doc.get("pools")
    if not isinstance(pools, list):
        return None
    for pool in pools:
        if not isinstance(pool, dict) or pool.get("capacity_backend") != "gcp-attach":
            continue
        opts = pool.get("provider_options")
        if isinstance(opts, dict) and isinstance(nid := opts.get("tpu_node_id"), str) and nid.strip():
            return nid.strip()
    return None


class _ConnectTpu(tp.Protocol):
    def __call__(self, base_url: str, project: str, zone: str, name: str, /, *, account: str | None = None) -> int: ...


def _connect_args(project: str, zone: str, name: str, account: str | None) -> list[str]:
    args = ["gcp", "connect", "--tpu", name, "--project", project, "--zone", zone]
    if account is not None:
        args.extend(["--account", account])
    return args


def _run_connect(
    base_url: str,
    project: str,
    zone: str,
    name: str,
    *,
    account: str | None = None,
    org_id: str | None = None,
    project_id: str | None = None,
    token: str | None = None,
    dev_user: str | None = None,
    dev_roles: tuple[str, ...] = (),
) -> int:
    import subprocess

    from eyvan._internal.subprocess_env import provider_cli_env

    argv = [sys.executable, "-m", "eyvan.sdk.cli", "--url", base_url]
    for flag, val in (("--org", org_id), ("--project", project_id), ("--user", dev_user)):
        if val:
            argv.extend([flag, val])
    if dev_roles and not token:
        argv.extend(["--role", ",".join(dev_roles)])
    argv.extend(_connect_args(project, zone, name, account))
    env = provider_cli_env()
    if token or dev_roles:
        for key in ("EYVAN_TOKEN", "EYVAN_DEV_USER", "EYVAN_ROLE"):
            env.pop(key, None)
    if token:
        env["EYVAN_TOKEN"] = token
    try:
        stdout: int | None = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        stdout = None
    return subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=stdout, env=env, check=False).returncode


def _lookup_discovered_tpu(
    target: str,
    *,
    zone: str | None = None,
    index: DiscoveryIndex | None = None,
    note: tp.Callable[[str], None] | None = None,
    force_refresh: bool = False,
    by_shape: TpuConfig | None = None,
) -> DiscoveredTpu | None:
    from eyvan.capacity.providers.gcp.tpu_discovery import DEFAULT_MAX_AGE_S, DiscoveryIndex
    from eyvan.capacity.providers.gcp.tpu_nodes import TpuApiError

    def candidates(snapshot: DiscoverySnapshot) -> tuple[DiscoveredTpu, ...]:
        if by_shape is None:
            return snapshot.candidates(target, zone=zone)
        return snapshot.resolve_by_shape(
            target,
            zone=zone,
            capacity_class=by_shape.capacity_class.value if by_shape.capacity_class_explicit else None,
            preferred_project=_preferred_gcp_project(),
        )

    say = note or _stderr_note
    index = index if index is not None else DiscoveryIndex()
    snapshot = None if force_refresh else index.load()
    if snapshot is None or snapshot.age_s() > DEFAULT_MAX_AGE_S or not (matches := candidates(snapshot)):
        try:
            snapshot = index.refresh()
        except (TpuApiError, OSError, ValueError) as exc:
            say(f"could not list your GCP TPUs to look up {target!r}: {exc}")
            return None
        if snapshot.age_s() > DEFAULT_MAX_AGE_S or not (matches := candidates(snapshot)):
            return None
    if len(matches) > 1:
        names = ", ".join(f"{t.fleet} ({t.project}/{t.zone})" for t in matches)
        raise ValueError(f"TPU {target!r} exists in more than one place; use its fleet name: {names}")
    node = matches[0]
    if not node.accounts and snapshot.account:
        return replace(node, accounts=(snapshot.account,))
    return node


def _connect_tpu_node(
    base_url: str,
    tpu: DiscoveredTpu,
    *,
    label: str,
    connect: _ConnectTpu = _run_connect,
    note: tp.Callable[[str], None] | None = None,
) -> str:
    say = note or _stderr_note
    if tpu.state != "READY":
        raise ValueError(f"TPU {label!r} is {tpu.state}, not READY; wait for READY before connecting")
    say(f"{label} is TPU {tpu.project}/{tpu.zone}/{tpu.name} ({tpu.accelerator_type}); connecting it now")
    account = tpu.accounts[0] if tpu.accounts else None
    options = {"account": account} if account is not None else {}
    if connect(base_url, tpu.project, tpu.zone, tpu.name, **options) != 0:
        retry = shlex.join(_connect_args(tpu.project, tpu.zone, tpu.name, account))
        raise RuntimeError(
            f"could not connect TPU {tpu.project}/{tpu.zone}/{tpu.name} (see the failed step above); "
            f"retry with: eyvan {retry}"
        )
    return tpu.fleet


def _connect_discovered_tpu(
    client: EyvanClient,
    fleet: str | None,
    base_url: str,
    *,
    zone: str | None = None,
    index: DiscoveryIndex | None = None,
    connect: _ConnectTpu = _run_connect,
    note: tp.Callable[[str], None] | None = None,
    node: DiscoveredTpu | None = None,
    config: TpuConfig | None = None,
    scope: tuple[str, str] | None = None,
) -> str | None:
    transport = getattr(client, "_transport", None) if fleet else None
    if not fleet or transport is None:
        return fleet
    exists, fleet_doc = _fleet_status_doc(transport, fleet)
    if exists is None:
        return fleet
    if not exists:
        node = node or _lookup_discovered_tpu(fleet, zone=zone, index=index, note=note)
        if node is None:
            return fleet
        if node.fleet != fleet:
            if scope is not None:
                from eyvan.capacity.providers.gcp.tpu_discovery import tpu_match_rank

                pools = client.list_capacity(org_id=scope[0], project_id=scope[1], legacy_only=True)
                for pool in pools:
                    if pool.enabled and pool.fleet != node.fleet and tpu_match_rank(fleet, pool.fleet) is not None:
                        raise ValueError(f"TPU {fleet!r} is ambiguous between {pool.fleet!r} and {node.fleet!r}")
            exists, fleet_doc = _fleet_status_doc(transport, node.fleet)
            if exists is None:
                return fleet
    canonical = node.fleet if node else fleet
    if (node_id := _attach_node_id(fleet_doc)) is not None:
        cells = fleet_doc.get("cells") if fleet_doc else None
        live = isinstance(cells, list) and any(
            isinstance(c, dict) and str(c.get("state")).lower() in {"ready", "starting", "registering"} for c in cells
        )
        if live and node is None:
            from eyvan.capacity.providers.gcp.tpu_discovery import DEFAULT_MAX_AGE_S, DiscoveryIndex

            cached = (index or DiscoveryIndex()).load()
            if cached is not None and cached.age_s() <= DEFAULT_MAX_AGE_S:
                node = cached.resolve(canonical, zone=zone)
        elif not live and (node is None or node.node_id == node_id):
            node = _lookup_discovered_tpu(canonical, zone=zone, index=index, note=note, force_refresh=True)
        if node and node.node_id != node_id:
            raise RuntimeError(
                f"TPU {node.name!r} was recreated; fleet {canonical!r} belongs to a different node. "
                "Ask an operator to review the old attachment and run `eyvan gcp connect` with a new --fleet NAME."
            )
    if exists or node is None:
        if canonical != fleet:
            (note or _stderr_note)(f"{fleet} is already connected; using its fleet {canonical}")
        return canonical
    if config is not None and (
        config.type != node.accelerator_type
        or (config.capacity_class_explicit and config.capacity_class.value != node.capacity_class)
    ):
        raise ValueError(f"TPU {fleet!r} does not match the requested shape or capacity_class")
    return _connect_tpu_node(base_url, node, label=fleet, connect=connect, note=note)


def _validate_native_gcp_artifact_override(artifact_uri: str | None, artifact_store: ArtifactStore | None) -> None:
    if artifact_uri is not None and not artifact_uri.startswith("gs://"):
        raise ValueError(
            "the local native GCP runtime requires GCS-backed callable artifacts; omit artifact_uri to use its "
            "configured GCS root, or pass a gs:// URI"
        )
    if artifact_store is not None and not isinstance(artifact_store, _attr("GCSArtifactStore")):
        raise ValueError(
            "the local native GCP runtime requires a GCSArtifactStore; omit artifact_store to use its configured "
            "GCS root, or pass a GCSArtifactStore"
        )


def init(
    address: str | None = None,
    /,
    *,
    fleet: str | None = None,
    org_id: str | None = None,
    project_id: str | None = None,
    artifact_uri: str | None = None,
    artifact_store: ArtifactStore | None = None,
    submitter: CallableSubmitter[tp.NoReturn] | None = None,
    signing_key: bytes | str | None = None,
    base_url: str | None = None,
    token: str | None = None,
    dev_user: str | None = None,
    environ: tp.Mapping[str, str] | None = None,
) -> ExecutionContext[tp.NoReturn]:
    """Connect this process to a control plane, and return what it connected to."""

    if address is not None and base_url is not None and address != base_url:
        raise ValueError("Eyvan init accepts address or base_url, not both")
    if artifact_uri is not None and artifact_store is not None:
        raise ValueError("Eyvan init accepts artifact_uri or artifact_store, not both")
    base_url = base_url if base_url is not None else address
    environment = os.environ if environ is None else environ
    active_context = _attr("get_active_context")(_attr("context_config_path")(environment))
    in_job = _attr("in_job_context")(environment) is not None
    node_context = None if in_job else _attr("discover_node_context")(environment)

    def _pick(explicit: str | None, env_key: str, ctx_attr: str, default: str | None = None) -> str | None:
        return (
            _optional(
                explicit
                or environment.get(env_key)
                or (getattr(active_context, ctx_attr) if active_context else None)
                or (getattr(node_context, ctx_attr) if node_context else None)
            )
            or default
        )

    configured_fleet = _pick(fleet, "EYVAN_FLEET", "fleet")
    configured_org = _pick(org_id, "EYVAN_ORG", "org_id", _attr("DEFAULT_ORG_ID")) or _attr("DEFAULT_ORG_ID")
    configured_project = _pick(project_id, "EYVAN_PROJECT", "project_id", _attr("DEFAULT_PROJECT_ID")) or _attr(
        "DEFAULT_PROJECT_ID"
    )
    configured_key = signing_key if signing_key is not None else environment.get("EYVAN_CALLABLE_SIGNING_KEY")
    if isinstance(configured_key, str):
        configured_key = configured_key.encode()
    if submitter is None:
        reject_remote_callable_signing_key(configured_key)
    endpoint = _attr("ControlPlaneEndpoint").parse(
        _pick(base_url, "EYVAN_URL", "base_url", _attr("DEFAULT_BASE_URL")) or _attr("DEFAULT_BASE_URL")
    )
    configured_artifact_uri = artifact_uri or environment.get("EYVAN_ARTIFACT_URI")
    requires_default_client = submitter is None or (artifact_store is None and configured_artifact_uri is None)
    runtime_profile = _configured_gcp_runtime_profile(endpoint)
    if runtime_profile is not None:
        _validate_native_gcp_artifact_override(configured_artifact_uri, artifact_store)
    if requires_default_client and endpoint.is_loopback and not in_job:
        runtime_profile = _prepared_gcp_runtime_profile(endpoint, runtime_profile)
        if runtime_profile is None:
            _attr("ensure_loopback_control_plane")(endpoint)

    client = None
    identity = None
    if requires_default_client:
        from eyvan.sdk.client.sync import EyvanClient

        default_role = (
            "fleet_admin"
            if endpoint.is_loopback
            and token is None
            and dev_user is None
            and not any(environment.get(k) is not None for k in ("EYVAN_TOKEN", "EYVAN_DEV_USER", "EYVAN_ROLE"))
            else "operator"
        )
        warn = lambda message: warnings.warn(message, RuntimeWarning, stacklevel=2)  # noqa: E731
        identity = _attr("resolve_control_plane_identity")(
            endpoint,
            token=(
                token
                or environment.get("EYVAN_TOKEN")
                or _attr("team_token_or_warn")(endpoint.url, warn=warn)
                or _attr("discover_node_token_or_warn")(endpoint, environment, warn=warn)
            ),
            dev_user=dev_user or environment.get("EYVAN_DEV_USER"),
            dev_org=configured_org,
            dev_project=configured_project,
            dev_roles=environment.get("EYVAN_ROLE", default_role),
        )
        client = EyvanClient(base_url=endpoint.url, identity=identity)

    if artifact_store is None:
        uri = configured_artifact_uri or (runtime_profile.artifact_root_uri if runtime_profile is not None else None)
        if uri is not None:
            artifact_store = _attr("artifact_store_from_uri")(uri)
        else:
            if client is None:
                raise RuntimeError("Eyvan managed artifacts require the default SDK client")
            artifact_store = _attr("EyvanManagedArtifactStore")(
                client, org_id=configured_org, project_id=configured_project
            )

    cache_dir = active_context.autoscale_cache_dir if active_context is not None else None
    if submitter is None:
        from eyvan.capacity.autoscale import AutoscaleConfigCache

        if client is None:
            raise RuntimeError("Eyvan callable submission requires the default SDK client")
        submitter = _attr("EyvanCallableSubmitter")[tp.NoReturn](
            client, artifact_store, queue_admission_cache=AutoscaleConfigCache(cache_dir)
        )

    auto_connect_tpus = False
    tpu_connector: _ConnectTpu | None = None
    if client is not None and endpoint.is_loopback and not in_job:
        if runtime_profile is not None:
            from eyvan.capacity.providers.gcp.tpu_discovery import refresh_in_background

            auto_connect_tpus = True
            tpu_connector = functools.partial(
                _run_connect,
                org_id=configured_org,
                project_id=configured_project,
                token=identity.token,
                dev_user=identity.dev_user,
                dev_roles=identity.dev_roles,
            )
            configured_fleet = _connect_discovered_tpu(
                client,
                configured_fleet,
                endpoint.url,
                connect=tpu_connector,
                scope=(configured_org, configured_project),
            )
            refresh_in_background()
        _ensure_fleet_applied(client, configured_fleet, cache_dir)

    context = ExecutionContext(
        fleet=configured_fleet,
        org_id=configured_org,
        project_id=configured_project,
        artifact_store=artifact_store,
        submitter=submitter,
        signing_key=configured_key or None,
        base_url=endpoint.url,
        auto_connect_tpus=auto_connect_tpus,
        tpu_connector=tpu_connector,
    )
    global _context
    with _context_lock:
        _context = context
    return context


def get_context() -> ExecutionContext[tp.NoReturn]:
    """Return the configured context, lazily loading the active CLI context."""

    with _context_lock:
        return _context if _context is not None else init()


def _zero_arg_invocation(fn: tp.Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> tp.Callable[[], R]:
    def invoke() -> R:
        return fn(*args, **kwargs)

    return invoke


def _callable_workspace_root(fn: tp.Callable[..., tp.Any]) -> Path | None:
    filename = getattr(getattr(fn, "__code__", None), "co_filename", "")
    if not isinstance(filename, str) or not filename.endswith(".py"):
        return None
    source = Path(filename).resolve()
    # A loose script in HOME is not consent to upload the user's entire directory.
    if Path.home().resolve().is_relative_to(source.parent):
        return None
    return source.parent if source.is_file() else None


def _match_connected_fleet_pool(
    pools: tp.Sequence[CapacityPoolResponse], config: TpuConfig, explicit_fleet: str | None
) -> CapacityPoolResponse | None:
    from eyvan.capacity.providers.gcp.tpu_discovery import tpu_match_rank

    ranked: dict[int, list[CapacityPoolResponse]] = {}
    for pool in pools:
        if not pool.enabled or (config.zone and pool.zone != config.zone):
            continue
        if explicit_fleet and tpu_match_rank(explicit_fleet, pool.fleet) is None:
            continue
        if (rank := tpu_match_rank(config.type, pool.fleet)) is not None:
            ranked.setdefault(rank, []).append(pool)
    if not ranked:
        return None
    hits = ranked[min(ranked)]
    if len({p.fleet for p in hits}) > 1:
        raise ValueError(f"TPU {config.type!r} matches more than one connected fleet; use its full fleet name")
    if config.capacity_class_explicit:
        hits = [p for p in hits if p.capacity_class == config.capacity_class]
        if not hits:
            raise ValueError(f"TPU {config.type!r} does not match the requested capacity_class")
    if len(hits) > 1:
        raise ValueError(f"TPU fleet {config.type!r} has more than one pool; specify a shape and capacity_class")
    return hits[0]


def _preferred_gcp_project() -> str | None:
    try:
        from eyvan.storage import detect_gcp_context

        return detect_gcp_context(allow_gcloud=False).project
    except Exception:
        return None


def _auto_connect_tpu_for_shape(
    context: ExecutionContext[R],
    config: TpuConfig,
) -> tuple[TpuConfig, str] | None:
    from eyvan.capacity.hardware_catalog import shape_for

    if config.pods != 1 or not context.auto_connect_tpus or not context.base_url or shape_for(config.type) is None:
        return None
    if not isinstance(context.submitter, _attr("EyvanCallableSubmitter")):
        return None
    chosen = _lookup_discovered_tpu(config.type, index=context.tpu_discovery_index, by_shape=config)
    if chosen is None:
        return None
    adapted = config.for_target(chosen.accelerator_type, _attr("CapacityClass")(chosen.capacity_class))
    fleet = _connect_discovered_tpu(
        context.submitter.client,
        chosen.fleet,
        context.base_url,
        index=context.tpu_discovery_index,
        connect=context.tpu_connector or _run_connect,
        node=chosen,
        config=adapted,
    )
    return (adapted, fleet) if fleet else None


def _resolve_tpu_target(
    context: ExecutionContext[R],
    config: AcceleratorConfig,
    *,
    explicit_fleet: str | None,
    default_fleet: str | None,
) -> tuple[AcceleratorConfig, str | None]:
    from eyvan.domain.accelerators import parse_tpu_accelerator_type

    fleet = explicit_fleet or default_fleet
    if not isinstance(config, TpuConfig) or not isinstance(context.submitter, _attr("EyvanCallableSubmitter")):
        return config, fleet
    client = context.submitter.client
    base_url = context.base_url if context.auto_connect_tpus else None
    node = None
    if parse_tpu_accelerator_type(config.type.lower()) is None:
        from eyvan.capacity.providers.gcp.tpu_discovery import tpu_match_rank

        pools = client.list_capacity(org_id=context.org_id, project_id=context.project_id, legacy_only=True)
        if any(p.accelerator_type == config.type for p in pools):
            return config, fleet
        pool = _match_connected_fleet_pool(pools, config, explicit_fleet)
        if base_url:
            node = _lookup_discovered_tpu(config.type, zone=config.zone, index=context.tpu_discovery_index)
        if pool and node and pool.fleet != node.fleet:
            raise ValueError(f"TPU {config.type!r} is ambiguous between {pool.fleet!r} and {node.fleet!r}")
        if node:
            if config.pods != 1:
                raise ValueError(f"TPU {config.type!r} is a single node; request a shape for multi-slice placement")
            if explicit_fleet and tpu_match_rank(explicit_fleet, node.fleet, name=node.name) is None:
                raise ValueError(f"TPU {config.type!r} does not match fleet {explicit_fleet!r}")
            fleet = node.fleet
            config = config.for_target(node.accelerator_type, _attr("CapacityClass")(node.capacity_class))
        elif pool:
            fleet = pool.fleet
            config = config.for_target(pool.accelerator_type, pool.capacity_class)
        else:
            raise ValueError(f"Unknown TPU or fleet {config.type!r}; specify a TPU shape or full fleet name")

    # Exact requests are read-only until the plane admits the fingerprinted intent.
    if fleet and base_url and config.zone is None and config.pods == 1:
        from eyvan.capacity.hardware_catalog import shape_for

        if shape_for(config.type) is None:
            return config, fleet
        fleet = _connect_discovered_tpu(
            client,
            fleet,
            base_url,
            index=context.tpu_discovery_index,
            connect=context.tpu_connector or _run_connect,
            node=node,
            config=config,
            scope=(context.org_id, context.project_id),
        )
    return config, fleet


def _resolve_fleet_from_tpu(context: ExecutionContext[R], tpu: AcceleratorConfig) -> str:
    if not isinstance(context.submitter, _attr("EyvanCallableSubmitter")):
        raise RuntimeError(
            "Auto-resolving a fleet from a TpuConfig requires the default Eyvan callable submitter; "
            "pass fleet= or configure a submitter that supports capacity lookup"
        )
    explicit = getattr(tpu, "capacity_class_explicit", True)
    pools = context.submitter.client.list_capacity(
        org_id=context.org_id,
        project_id=context.project_id,
        accelerator_type=tpu.type,
        capacity_class=tpu.capacity_class if explicit else None,
        **({"legacy_only": True} if isinstance(tpu, TpuConfig) else {}),
    )
    if not explicit:
        cap_cls = _attr("CapacityClass")
        pools = [p for p in pools if p.capacity_class is tpu.capacity_class] or [
            p for p in pools if p.capacity_class is cap_cls.RESERVED
        ]
    if not pools:
        label, config_name = placement_error_labels(tpu)
        raise EyvanPlacementError(
            requested_accelerator_type=tpu.type,
            available_accelerator_types=(),
            scope=f"{context.org_id}/{context.project_id} with capacity class {tpu.capacity_class.value!r}",
            accelerator_label=label,
            config_name=config_name,
        )
    return next((p.fleet for p in pools if p.max_cells >= tpu.pods), pools[0].fleet)


def _callable_placement(
    context: ExecutionContext[R],
    config: AcceleratorConfig,
    *,
    fleet: str | None,
    default_fleet: str | None = None,
    python: str,
) -> tuple[AcceleratorConfig, str, CapacityIntent | None, str | None]:
    """Keep legacy pool lookup separate from an exact, fingerprinted TPU request."""
    config, target_fleet = _resolve_tpu_target(context, config, explicit_fleet=fleet, default_fleet=default_fleet)
    if not isinstance(config, TpuConfig) or config.zone is None:
        try:
            return config, target_fleet or _resolve_fleet_from_tpu(context, config), None, None
        except EyvanPlacementError:
            if isinstance(config, TpuConfig) and (connected := _auto_connect_tpu_for_shape(context, config)):
                return *connected, None, None
            raise

    from eyvan.capacity.intent import CapacityIntent

    capacity = CapacityIntent(
        accelerator_type=config.type,
        zone=config.zone,
        capacity_class=config.capacity_class,
        pods=config.pods,
        python=python,
        fleet_name=target_fleet,
    )
    if not isinstance(context.submitter, _attr("EyvanCallableSubmitter")):
        if target_fleet is None:
            raise RuntimeError("An exact TPU request with a custom submitter requires fleet=")
        return config, target_fleet, capacity, None

    decision = context.submitter.client.resolve_capacity(
        org_id=context.org_id, project_id=context.project_id, capacity=capacity
    )
    if decision.decision == "blocked" or decision.blocking_reasons:
        reason = "; ".join(decision.blocking_reasons) or "no compatible capacity"
        raise RuntimeError(f"TPU capacity blocked for {config.type} in {config.zone}: {reason}")
    if not decision.fleet_name or not decision.pool_id or not decision.fingerprint:
        raise RuntimeError("Incomplete TPU capacity decision; refusing to submit")
    for field_name, expected in capacity.model_dump(exclude_none=True).items():
        if getattr(decision, field_name) != expected:
            raise RuntimeError(f"TPU capacity decision does not match requested {field_name}; refusing to submit")
    return config, decision.fleet_name, capacity, decision.fingerprint


def _refuse_unplaceable_config(config: AcceleratorConfig) -> None:
    if isinstance(config, TpuConfig) and config.zone is not None and not config.capacity_class_explicit:
        raise ValueError("An exact TPU zone requires an explicit capacity_class or spot=True")
    if isinstance(config, GpuConfig) and is_driver_580_unsupported_gpu(config.type) and config.vm_image is None:
        raise NotImplementedError(
            f"Eyvan places a callable on a GPU pool, but the default GPU image installs NVIDIA driver 580, which "
            f"does not support Pascal or Volta (or older) GPUs like {config.type!r} -- a P100 or V100 cell runs the "
            f"job with an unusable GPU and still reports success. Set a pool `vm_image` (and pass "
            f"`GpuConfig(type={config.type!r}, vm_image=...)`) whose driver supports the accelerator, or use a "
            f"driver-580-supported GPU (T4, L4, A100, H100, H200, B200), TpuConfig, CpuConfig, ColabConfig, or "
            f"submit a command workload with `eyvan workload submit`."
        )


class Executable(tp.Generic[P, R]):
    """Side-effect-free callable wrapper produced by ``@execute``."""

    def __init__(
        self,
        fn: tp.Callable[P, R],
        config: AcceleratorConfig,
        context: ExecutionContext[R] | None,
        workspace: str | os.PathLike[str] | bool | None = None,
        fleet: str | None = None,
    ):
        self._fn = fn
        self._config = config
        self._context = context
        self._workspace = workspace
        self._fleet = fleet
        functools.update_wrapper(self, fn)

    @property
    def config(self) -> AcceleratorConfig:
        return self._config

    @property
    def fleet(self) -> str | None:
        return self._fleet

    def _build_workspace_bundle(self) -> tp.Any:
        explicit_root = None if (self._workspace is None or isinstance(self._workspace, bool)) else Path(self._workspace)
        auto_root = _callable_workspace_root(self._fn) if self._workspace is None else None
        for root, fail_loud in ((explicit_root, True), (auto_root, False)):
            if root is None:
                continue
            try:
                return _attr("build_workspace")(root)
            except _attr("WorkspaceError") as error:
                if fail_loud:
                    raise
                warnings.warn(
                    f"the callable's directory {root} could not be shipped as a workspace "
                    f"({error}); submitting without it",
                    stacklevel=3,
                )
        return None

    def submit(self, *args: P.args, **kwargs: P.kwargs) -> EyvanJob[R]:
        """Serialize and submit one invocation, returning its durable handle."""

        if (
            isinstance(self._config, ColabConfig)
            and self._fleet is None
            and (self._context is None or self._context.submitter is None)
        ):
            if os.environ.get("PYTHONPATH"):
                warnings.warn(
                    "PYTHONPATH is set in this process and does not travel to the workers "
                    "running the callable; ship the directories it names with @execute(..., workspace=...) instead",
                    stacklevel=2,
                )
            inspect.signature(self._fn).bind(*args, **kwargs)
            signing_key = self._context.signing_key if self._context is not None else None
            callable_artifact = _attr("dump_callable")(
                _zero_arg_invocation(self._fn, *args, **kwargs), signing_key=signing_key
            )
            bundle = self._build_workspace_bundle()
            workspace_signature = (
                hmac.new(signing_key, bundle.payload, hashlib.sha256).hexdigest()
                if bundle is not None and signing_key is not None
                else None
            )
            return tp.cast(
                EyvanJob[R],
                _attr("submit_direct_colab_callable")(
                    config=self._config,
                    callable_name=f"{self._fn.__module__}.{self._fn.__qualname__}",
                    artifact=callable_artifact,
                    workspace=bundle,
                    workspace_signature=workspace_signature,
                    signing_key=signing_key,
                ),
            )

        _refuse_unplaceable_config(self._config)
        inspect.signature(self._fn).bind(*args, **kwargs)
        context = self._context or get_context()
        if context.submitter is None:
            raise RuntimeError("Eyvan callable execution requires a configured CallableSubmitter")
        if os.environ.get("PYTHONPATH"):
            warnings.warn(
                "PYTHONPATH is set in this process and does not travel to the workers "
                "running the callable; ship the directories it names with @execute(..., workspace=...) instead",
                stacklevel=2,
            )
        callable_artifact = _attr("dump_callable")(
            _zero_arg_invocation(self._fn, *args, **kwargs), signing_key=context.signing_key
        )
        resolved_config, fleet, capacity, fingerprint = _callable_placement(
            context,
            self._config,
            fleet=self._fleet,
            default_fleet=context.fleet,
            python=callable_artifact.python,
        )
        artifact = context.artifact_store.put(callable_artifact)
        invocation_id = f"call-{uuid.uuid4().hex}"

        workspace_uri = workspace_sha256 = workspace_signature = None
        if (bundle := self._build_workspace_bundle()) is not None:
            workspace_uri = context.artifact_store.put_workspace(bundle.payload, bundle.sha256)
            workspace_sha256 = bundle.sha256
            if context.signing_key is not None:
                workspace_signature = hmac.new(context.signing_key, bundle.payload, hashlib.sha256).hexdigest()

        return context.submitter.submit_callable(
            CallableSubmission(
                invocation_id=invocation_id,
                fleet=fleet,
                org_id=context.org_id,
                project_id=context.project_id,
                callable_name=f"{self._fn.__module__}.{self._fn.__qualname__}",
                tpu=resolved_config,
                capacity=capacity,
                capacity_fingerprint=fingerprint,
                artifact=artifact,
                result_uri=context.artifact_store.allocate_result_uri(invocation_id),
                workspace_uri=workspace_uri,
                workspace_sha256=workspace_sha256,
                workspace_signature=workspace_signature,
            )
        )

    def remote(self, *args: P.args, **kwargs: P.kwargs) -> EyvanJob[R]:
        return self.submit(*args, **kwargs)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self.submit(*args, **kwargs).result()


_TPU_MULTISLICE_SHORTHAND = re.compile(r"^(?P<type>(?:v[0-9]|tpu[0-9])[a-z0-9]*-[1-9][0-9]*)[xX](?P<pods>[0-9]+)$")


def _parse_tpu_shorthand(shape: str) -> tuple[str, int]:
    normalized = shape.strip()
    matched = _TPU_MULTISLICE_SHORTHAND.fullmatch(normalized)
    return (matched.group("type"), int(matched.group("pods"))) if matched is not None else (normalized, 1)


def _resolve_capacity_class(value: CapacityClass | str) -> CapacityClass:
    cap_cls = _attr("CapacityClass")
    if isinstance(value, cap_cls):
        return value
    if isinstance(value, str):
        try:
            return cap_cls(value.strip().lower())
        except ValueError as error:
            raise ValueError(
                f"capacity_class must be a CapacityClass or one of {', '.join(item.value for item in cap_cls)}"
            ) from error
    raise ValueError("capacity_class must be a CapacityClass or string name")


def _resolve_cross_region_transfer_option(
    *, ban_cross_region_transfer: bool, cross_region_transfer: CrossRegionTransferPolicy | str | None
) -> CrossRegionTransferPolicy | None:
    if not isinstance(ban_cross_region_transfer, bool):
        raise ValueError("ban_cross_region_transfer must be a boolean")
    resolved = normalize_cross_region_transfer_policy(cross_region_transfer, label="execute")
    if ban_cross_region_transfer:
        ban = _attr("CrossRegionTransferPolicy").BAN
        if resolved is not None and resolved is not ban:
            raise ValueError(f"ban_cross_region_transfer=True conflicts with cross_region_transfer={resolved.value!r}")
        return ban
    return resolved


def execute(
    config: AcceleratorConfig | str | None = None,
    *,
    tpu: str | None = None,
    zone: str | None = None,
    spot: bool | None = None,
    context: ExecutionContext[R] | None = None,
    workspace: str | os.PathLike[str] | bool | None = None,
    setup: SetupValue = None,
    packages: tp.Sequence[str] = (),
    capacity_class: CapacityClass | str | None = None,
    fleet: str | None = None,
    reclaim_grace_seconds: int | None = None,
    reclaim_policy: ReclaimPolicy | None = None,
    ban_cross_region_transfer: bool = False,
    cross_region_transfer: CrossRegionTransferPolicy | str | None = None,
) -> tp.Callable[[tp.Callable[P, R]], Executable[P, R]]:
    """Decorate a function for durable execution. A zone and explicit class request exact TPU capacity."""

    if tpu is not None:
        if config is not None:
            raise ValueError("Pass either config or tpu=, not both")
        if not isinstance(tpu, str):
            raise TypeError("tpu= requires a TPU shape string")
        config = tpu
    if spot is not None:
        if spot is not True:
            raise ValueError("Use spot=True to request spot capacity or name a capacity_class explicitly")
        spot_class = _attr("CapacityClass").SPOT
        if capacity_class is not None and _resolve_capacity_class(capacity_class) is not spot_class:
            raise ValueError("spot=True conflicts with the requested capacity_class")
        capacity_class = spot_class

    normalized_fleet: str | None = None
    if fleet is not None:
        if not isinstance(fleet, str) or not fleet.strip():
            raise ValueError("fleet must be a non-empty string")
        normalized_fleet = fleet.strip()

    resolved_policy = _resolve_cross_region_transfer_option(
        ban_cross_region_transfer=ban_cross_region_transfer, cross_region_transfer=cross_region_transfer
    )
    if isinstance(config, str):
        if isinstance(packages, (str, bytes)) or not isinstance(packages, tp.Sequence):
            raise ValueError("packages must be a sequence of package requirement strings")
        tpu_type, pods = _parse_tpu_shorthand(config)
        tpu_kwargs: dict[str, tp.Any] = {
            "type": tpu_type,
            "zone": zone,
            "pods": pods,
            "dependencies": tuple(packages),
            "setup": setup,
            **{
                k: v
                for k, v in (
                    ("capacity_class", _resolve_capacity_class(capacity_class) if capacity_class is not None else None),
                    ("reclaim_grace_seconds", reclaim_grace_seconds),
                    ("reclaim_policy", reclaim_policy),
                    ("cross_region_transfer_policy", resolved_policy),
                )
                if v is not None
            },
        }
        resolved_config = tp.cast(AcceleratorConfig, TpuConfig(**tpu_kwargs))
    else:
        if isinstance(config, type) or not isinstance(config, AcceleratorConfig):
            raise TypeError(
                "execute requires a TpuConfig, GpuConfig, CpuConfig, or ColabConfig instance, "
                "or a TPU shape string like 'v5p-128'"
            )
        has_packages = isinstance(packages, (str, bytes)) or bool(packages)
        for bad, flag, target_arg in (
            (setup is not None, "setup=", "setup="),
            (has_packages, "packages=", "dependencies="),
            (zone is not None, "zone=", "zone="),
            (capacity_class is not None, "capacity_class=", "capacity_class="),
        ):
            if bad:
                raise ValueError(
                    f"{flag} cannot be combined with an already-constructed AcceleratorConfig; "
                    f"pass {target_arg} to TpuConfig/GpuConfig/CpuConfig/ColabConfig "
                    "or pass a TPU shape string to execute()"
                )
        resolved_config = with_reclaim_options(
            config,
            reclaim_grace_seconds=reclaim_grace_seconds,
            reclaim_policy=reclaim_policy,
            cross_region_transfer_policy=resolved_policy,
        )

    def decorate(fn: tp.Callable[P, R]) -> Executable[P, R]:
        if not callable(fn):
            raise TypeError("execute can only decorate callable objects")
        return Executable(fn, resolved_config, context, workspace, fleet=normalized_fleet)

    return decorate


__all__ = (
    "COLAB_GPUS",
    "COLAB_TPUS",
    "AcceleratorConfig",
    "CallableSubmission",
    "CallableSubmitter",
    "ColabAccelerator",
    "ColabConfig",
    "CpuConfig",
    "EasyDeLSetup",
    "Executable",
    "ExecutionContext",
    "EyvanJob",
    "EyvanJobError",
    "EyvanPlacementError",
    "EyvanUnavailableError",
    "GpuConfig",
    "JobBackend",
    "JobCompletion",
    "ReclaimPolicy",
    "SetupScript",
    "TpuConfig",
    "execute",
    "format_reclaim_status",
    "get_context",
    "init",
)
