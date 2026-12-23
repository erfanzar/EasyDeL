# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read existing Cloud TPU VM nodes over REST for attach and discovery flows."""

from __future__ import annotations

import ipaddress
import json
import re
import subprocess
import threading
import time
import typing as tp
from dataclasses import dataclass, field

from eyvan._internal.identifiers import stable_id
from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan.capacity.providers._common import run_gcloud_subprocess, sanitized_gcp_name, short_sha256
from eyvan.capacity.providers.gcp.accelerator_catalog import AcceleratorCatalogError, gcloud_access_token
from eyvan.records import CapacityClass

ATTACH_CAPACITY_BACKEND = "gcp-attach"
OPTION_NODE_NAME = "tpu_node"
OPTION_NODE_ID = "tpu_node_id"
OPTION_ENDPOINT_MODE = "endpoint_mode"
OPTION_GCLOUD_ACCOUNT = "gcloud_account"
OPTION_SSH_ENTRY = "ssh_entry"
OPTION_TUNNEL_PORTS = "tunnel_ports"
OPTION_WORKER_PORT = "worker_port"
ENDPOINT_MODES = ("public", "internal", "tunnel")

REQUEST_TIMEOUT_S = 30.0
PAGE_SIZE = 500
_AUTH_RETRY = frozenset({401, 403})
_FORBIDDEN_REMINT_INTERVAL_S = 60.0
_RETRYABLE = frozenset({408, 429, 500, 502, 503, 504})
_TPU_NODES = "https://tpu.googleapis.com/v2/projects/{project}/locations/{zone}/nodes"
_TPU_NODE = "https://tpu.googleapis.com/v2/projects/{project}/locations/{zone}/nodes/{name}"
_PROJECTS = "https://cloudresourcemanager.googleapis.com/v1/projects"
_NAME = re.compile(r"^[a-z]([-_a-z0-9]*[a-z0-9])?$")
_FLEET_NAME = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$")
GCLOUD_ACCOUNT_PATTERN = r"^[a-zA-Z0-9_][a-zA-Z0-9._%+~-]{0,63}@[a-zA-Z0-9.-]{1,190}\.[a-zA-Z0-9-]{1,63}$"


class TpuApiError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool, status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class TpuNodeParseError(ValueError):
    """The Cloud TPU API returned a node document Eyvan cannot interpret."""


@dataclass(frozen=True, slots=True)
class GcpProject:
    project_id: str
    name: str | None
    state: str | None


@dataclass(frozen=True, slots=True)
class TpuHost:
    internal_ip: str | None
    external_ip: str | None


@dataclass(frozen=True, slots=True)
class TpuNode:
    project: str
    zone: str
    name: str
    node_id: str
    accelerator_type: str
    state: str
    health: str | None
    capacity_class: CapacityClass
    hosts: tuple[TpuHost, ...]
    network: str | None
    subnetwork: str | None
    tags: tuple[str, ...]
    labels: dict[str, str] = field(default_factory=dict)
    runtime_version: str | None = None
    service_account: str | None = None

    @property
    def spot(self) -> bool:
        return self.capacity_class is CapacityClass.SPOT

    @property
    def region(self) -> str:
        region, sep, suffix = self.zone.rpartition("-")
        if not sep or not region or not suffix:
            raise TpuNodeParseError(f"invalid zone {self.zone!r}")
        return region

    def endpoint_ips(self, mode: str) -> tuple[str, ...] | None:
        if mode not in ENDPOINT_MODES:
            raise ValueError(f"endpoint mode must be one of {ENDPOINT_MODES}, not {mode!r}")
        if not self.hosts:
            return None
        addrs = [h.external_ip if mode == "public" else h.internal_ip for h in self.hosts]
        return None if any(a is None for a in addrs) else tuple(tp.cast(str, a) for a in addrs)


def _opt_str(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _ip(value: object, *, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise TpuNodeParseError(f"TPU node returned an invalid {label}")
    try:
        return str(ipaddress.ip_address(value.strip()))
    except ValueError as exc:
        raise TpuNodeParseError(f"TPU node returned an invalid {label}") from exc


def node_capacity_class(document: JsonObject) -> CapacityClass:
    if is_json_object(sched := document.get("schedulingConfig")):
        if sched.get("spot") is True or sched.get("preemptible") is True:
            return CapacityClass.SPOT
        if sched.get("reserved") is True:
            return CapacityClass.RESERVED
    return CapacityClass.ON_DEMAND


def parse_tpu_node(document: object, *, project: str) -> TpuNode:
    if not is_json_object(document):
        raise TpuNodeParseError("TPU node document must be an object")
    if not isinstance(res := document.get("name"), str):
        raise TpuNodeParseError("TPU node document has no name")
    parts = res.split("/")
    if len(parts) != 6 or parts[0] != "projects" or parts[2] != "locations" or parts[4] != "nodes":
        raise TpuNodeParseError(f"unexpected TPU node resource name {res!r}")
    zone = parts[3]
    name = parts[5]
    if not isinstance(nid := document.get("id"), str) or not nid.strip():
        raise TpuNodeParseError(f"TPU node {name!r} has no id")
    if not isinstance(accel := document.get("acceleratorType"), str) or not accel.strip():
        raise TpuNodeParseError(f"TPU node {name!r} has no acceleratorType")
    raw_st = document.get("state")
    state = raw_st.strip().upper() if isinstance(raw_st, str) and raw_st.strip() else "STATE_UNSPECIFIED"
    hosts: list[TpuHost] = []
    if (raw_eps := document.get("networkEndpoints")) is not None:
        if not isinstance(raw_eps, list):
            raise TpuNodeParseError(f"TPU node {name!r} returned invalid networkEndpoints")
        for raw in raw_eps:
            if not is_json_object(raw):
                raise TpuNodeParseError(f"TPU node {name!r} returned an invalid network endpoint")
            ac = raw.get("accessConfig")
            hosts.append(
                TpuHost(
                    internal_ip=_ip(raw.get("ipAddress"), label="IP address"),
                    external_ip=_ip(ac.get("externalIp"), label="external IP") if is_json_object(ac) else None,
                )
            )
    net_cfg = document.get("networkConfig") if is_json_object(document.get("networkConfig")) else {}
    raw_tags = document.get("tags")
    raw_labels = document.get("labels")
    sa = document.get("serviceAccount")
    return TpuNode(
        project=project,
        zone=zone,
        name=name,
        node_id=nid.strip(),
        accelerator_type=accel.strip().lower(),
        state=state,
        health=_opt_str(document.get("health")),
        capacity_class=node_capacity_class(document),
        hosts=tuple(hosts),
        network=_opt_str(net_cfg.get("network")),
        subnetwork=_opt_str(net_cfg.get("subnetwork")),
        tags=tuple(t for t in raw_tags if isinstance(t, str)) if isinstance(raw_tags, list) else (),
        labels={str(k): str(v) for k, v in raw_labels.items() if isinstance(v, str)}
        if is_json_object(raw_labels)
        else {},
        runtime_version=_opt_str(document.get("runtimeVersion")),
        service_account=_opt_str(sa.get("email")) if is_json_object(sa) else None,
    )


def attach_management_uid(*, project: str, zone: str, name: str, node_id: str) -> str:
    return stable_id("gcp-attach", project, zone, name, node_id)


def attach_fleet_name(*, project: str, zone: str, name: str) -> str:
    digest = short_sha256(f"{project}\0{zone}\0{name}", 8)
    candidate = sanitized_gcp_name(name, prefix="tpu-", suffix=f"-{digest}", default="tpu")
    if not _FLEET_NAME.fullmatch(candidate):
        raise ValueError(f"could not derive a valid fleet name for TPU {name!r}")
    return candidate


def validate_node_name(name: str) -> str:
    val = name.strip()
    if not val or len(val) > 63 or not _NAME.fullmatch(val):
        raise ValueError(f"invalid TPU node name {name!r}")
    return val


def gcloud_accounts(timeout_s: float = 15.0) -> dict[str, bool]:
    """Return local email identities with the active login first, without changing it."""
    try:
        res = run_gcloud_subprocess(("auth", "list", "--format=json(account,status)", "--quiet"), timeout_s=timeout_s)
        rows = json.loads(res.stdout) if res.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        rows = None
    if not isinstance(rows, list):
        raise TpuApiError("Could not list local gcloud accounts. Check `gcloud auth list`.", retryable=True)
    accounts: dict[str, bool] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(email := row.get("account"), str):
            continue
        if re.fullmatch(GCLOUD_ACCOUNT_PATTERN, email):
            accounts[email] = row.get("status") == "ACTIVE" or accounts.get(email, False)
    return dict(sorted(accounts.items(), key=lambda item: (not item[1], item[0])))


def gcloud_active_account(timeout_s: float = 15.0) -> str | None:
    try:
        res = run_gcloud_subprocess(("config", "get-value", "account"), timeout_s=timeout_s)
    except (OSError, subprocess.SubprocessError):
        return None
    acct = (res.stdout or "").strip()
    return None if res.returncode != 0 or not acct or acct == "(unset)" or len(acct) > 320 else acct


@dataclass
class TpuNodeApi:
    token_source: tp.Callable[[], str] = gcloud_access_token
    transport: tp.Any = None
    _token: str | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _forbidden_remint_at: float = field(default=float("-inf"), init=False, repr=False)
    account_source: tp.Callable[[], str | None] | None = None

    @classmethod
    def for_account(cls, account: str) -> TpuNodeApi:
        """Keep the bearer cache and every re-mint bound to a single login."""
        from eyvan.capacity.providers.gcp import accelerator_catalog

        if not re.fullmatch(GCLOUD_ACCOUNT_PATTERN, account):
            raise ValueError("Invalid gcloud account email")
        return cls(
            token_source=lambda: accelerator_catalog.gcloud_access_token(account=account), account_source=lambda: account
        )

    def account(self) -> str | None:
        src = self.account_source or (gcloud_active_account if self.token_source is gcloud_access_token else None)
        if src is None:
            return None
        try:
            return src()
        except Exception:
            return None

    def _may_remint(self, status: int) -> bool:
        if status != 403:
            return status in _AUTH_RETRY
        with self._lock:
            now = time.monotonic()
            if now - self._forbidden_remint_at < _FORBIDDEN_REMINT_INTERVAL_S:
                return False
            self._forbidden_remint_at = now
            return True

    def _bearer(self, stale: str | None = None) -> str:
        with self._lock:
            if self._token is None or self._token == stale:
                try:
                    self._token = self.token_source()
                except AcceleratorCatalogError as exc:
                    raise TpuApiError(str(exc), retryable=False) from exc
            return self._token

    def _get(self, url: str, params: dict[str, tp.Any] | None = None) -> tuple[int, JsonObject]:
        import httpx

        kw: dict[str, tp.Any] = {"timeout": REQUEST_TIMEOUT_S, "trust_env": False}
        if self.transport is not None:
            kw["transport"] = self.transport
        token = self._bearer()
        try:
            with httpx.Client(**kw) as client:
                resp = client.get(url, params=params, headers={"Authorization": f"Bearer {token}"})
                if self._may_remint(resp.status_code):
                    token = self._bearer(token)
                    resp = client.get(url, params=params, headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError as exc:
            raise TpuApiError(f"request to {url.split('?')[0]} failed: {type(exc).__name__}", retryable=True) from exc
        try:
            body = resp.json() if resp.content else {}
        except ValueError:
            body = {}
        return resp.status_code, body if is_json_object(body) else {}

    @staticmethod
    def _failure(status: int, body: JsonObject, what: str) -> TpuApiError:
        err = body.get("error")
        msg = err.get("message") if is_json_object(err) else None
        return TpuApiError(
            f"{what}: {msg if isinstance(msg, str) and msg else f'HTTP {status}'}",
            retryable=status in _RETRYABLE,
            status=status,
        )

    def _paginate(self, url: str, what: str) -> tp.Iterator[JsonObject]:
        page: str | None = None
        while True:
            st, body = self._get(url, {"pageSize": PAGE_SIZE, **({"pageToken": page} if page else {})})
            if st != 200:
                raise self._failure(st, body, what)
            yield body
            if not isinstance(next_page := body.get("nextPageToken"), str) or not next_page:
                return
            page = next_page

    def list_projects(self) -> tuple[GcpProject, ...]:
        projects = [
            GcpProject(pid, _opt_str(item.get("name")), state)
            for body in self._paginate(_PROJECTS, "could not list GCP projects")
            for item in body.get("projects") or []
            if is_json_object(item)
            and isinstance(pid := item.get("projectId"), str)
            and pid
            and (state := _opt_str(item.get("lifecycleState"))) in (None, "ACTIVE")
        ]
        return tuple(sorted(projects, key=lambda p: p.project_id))

    def list_nodes(self, project: str, *, zone: str = "-") -> tuple[tuple[TpuNode, ...], tuple[str, ...]]:
        nodes: list[TpuNode] = []
        unreachable: list[str] = []
        for body in self._paginate(
            _TPU_NODES.format(project=project, zone=zone), f"could not list TPU nodes in {project}"
        ):
            nodes.extend(parse_tpu_node(item, project=project) for item in body.get("nodes") or [])
            unreachable.extend(loc for loc in body.get("unreachable") or [] if isinstance(loc, str))
        return tuple(sorted(nodes, key=lambda n: (n.zone, n.name))), tuple(sorted(set(unreachable)))

    def get_node(self, project: str, zone: str, name: str) -> TpuNode | None:
        st, body = self._get(_TPU_NODE.format(project=project, zone=zone, name=validate_node_name(name)))
        if st == 404:
            return None
        if st != 200:
            raise self._failure(st, body, f"could not read TPU node {name!r} in {zone}")
        return parse_tpu_node(body, project=project)


__all__ = (
    "ATTACH_CAPACITY_BACKEND",
    "ENDPOINT_MODES",
    "GCLOUD_ACCOUNT_PATTERN",
    "OPTION_ENDPOINT_MODE",
    "OPTION_GCLOUD_ACCOUNT",
    "OPTION_NODE_ID",
    "OPTION_NODE_NAME",
    "OPTION_SSH_ENTRY",
    "OPTION_TUNNEL_PORTS",
    "OPTION_WORKER_PORT",
    "GcpProject",
    "TpuApiError",
    "TpuHost",
    "TpuNode",
    "TpuNodeApi",
    "TpuNodeParseError",
    "attach_fleet_name",
    "attach_management_uid",
    "gcloud_accounts",
    "gcloud_active_account",
    "node_capacity_class",
    "parse_tpu_node",
    "validate_node_name",
)
