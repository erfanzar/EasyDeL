# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Concurrent multi-zone Cloud TPU queued-resource race with guaranteed cleanup sweep."""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import tempfile
import threading
import time
import typing as tp
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from eyvan._internal.compat import StrEnum
from eyvan._internal.json_types import JsonObject, is_json_object
from eyvan._internal.subprocess_env import provider_cli_env
from eyvan.capacity.providers._common import BearerTokenMixin
from eyvan.capacity.providers.gcp.queued_resources import default_runtime_version

API = "https://tpu.googleapis.com/v2alpha1"
RACE_LABEL = "eyvan-race"
NAME_PREFIX = "eyvan-race-"
RECEIPT_DIRECTORY = Path("~/.eyvan/races")

_ZONE = re.compile(r"^[a-z]+-[a-z]+[0-9]+-[a-z][a-z0-9]*$")
_ACCELERATOR = re.compile(r"^[a-z0-9]+-[0-9]+$")
_RUN_ID = re.compile(r"^[0-9a-f]{8}$")
_PROJECT_ID = re.compile(r"^[a-z][-a-z0-9]{4,28}[a-z0-9]$")
_OPERATION_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")
_RETRYABLE = frozenset({429, 500, 502, 503, 504})
_PAGE_SIZE = 500
_ENDED_STATES = frozenset({"FAILED", "SUSPENDING", "SUSPENDED", "DELETING"})
_TRANSIENT_RATE_PHRASES = (
    "rate limit",
    "rate_limit",
    "too many requests",
    "queries per",
    "requests per",
    "per minute",
    "per second",
)
_PERMANENT_QUOTA_PHRASES = ("limit: 0", "quota limit", "quota exceeded", "exceeded quota", "insufficient quota")


def _is_permanent_quota_429(doc: JsonObject) -> bool:
    text = error_text(doc).lower()
    if any(p in text for p in _TRANSIENT_RATE_PHRASES):
        return False
    err = doc.get("error")
    if is_json_object(err) and isinstance(details := err.get("details"), list):
        for entry in details:
            if is_json_object(entry) and isinstance(reason := entry.get("reason"), str):
                upper = reason.upper()
                if "RATE_LIMIT" in upper:
                    return False
                if upper == "QUOTA_EXCEEDED":
                    return True
    return any(p in text for p in _PERMANENT_QUOTA_PHRASES) or (
        is_json_object(err) and str(err.get("status", "")).upper() == "RESOURCE_EXHAUSTED" and "quota" in text
    )


class RaceOutcome(StrEnum):
    GRANTED = "granted"
    REFUSED = "refused"
    REJECTED = "rejected"
    FAILED = "failed"
    SUSPENDED = "suspended"
    WAITING = "waiting"
    CANCELLED = "cancelled"
    ERROR = "error"
    RUNNING = "running"


class TpuQueueApi(tp.Protocol):
    def list_zones(self, project: str) -> list[str]: ...
    def offers(self, project: str, zone: str, accelerator_type: str) -> bool | None: ...
    def create(self, project: str, zone: str, name: str, body: JsonObject) -> tuple[int, JsonObject]: ...
    def operation(self, name: str) -> tuple[int, JsonObject]: ...
    def get(self, project: str, zone: str, name: str) -> tuple[int, JsonObject]: ...
    def delete(self, project: str, zone: str, name: str) -> tuple[int, JsonObject]: ...
    def list_requests(self, project: str, zone: str) -> tuple[int, list[str]]: ...
    def list_nodes(self, project: str, zone: str) -> tuple[int, list[str]]: ...
    def delete_node(self, project: str, zone: str, name: str) -> tuple[int, JsonObject]: ...


def gcloud_token(
    account: str | None = None,
    *,
    runner: tp.Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    timeout_s: float = 60.0,
) -> str:
    env = provider_cli_env(overrides={"CLOUDSDK_CORE_ACCOUNT": account} if account else None)
    try:
        res = runner(
            ["gcloud", "auth", "print-access-token"],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"could not run gcloud to mint a token: {exc}") from exc
    if res.returncode != 0 or not (token := (res.stdout or "").strip()):
        detail = (res.stderr or "").strip().splitlines()
        raise RuntimeError(
            f"gcloud could not mint a token{f' for {account}' if account else ''}: {detail[-1:] or res.returncode}"
        )
    return token


@dataclass
class TpuQueueRest(BearerTokenMixin):
    token_source: tp.Callable[[], str]
    transport: tp.Any = None
    timeout_s: float = 30.0
    sleep: tp.Callable[[float], None] = time.sleep
    _token: str | None = field(default=None, init=False, repr=False)
    _token_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def _call(
        self, method: str, url: str, *, body: JsonObject | None = None, params: dict[str, tp.Any] | None = None
    ) -> tuple[int, JsonObject]:
        import httpx

        kwargs: dict[str, tp.Any] = {"timeout": self.timeout_s, "trust_env": False}
        if self.transport is not None:
            kwargs["transport"] = self.transport
        token = self._refresh_token(None)
        reminted = False
        failure = "no answer"
        for attempt in range(4):
            try:
                with httpx.Client(**kwargs) as client:
                    resp = client.request(
                        method, url, json=body, params=params, headers={"Authorization": f"Bearer {token}"}
                    )
            except httpx.HTTPError as exc:
                failure = type(exc).__name__
                if method != "GET":
                    # A lost create needs reconciliation. A lost delete needs
                    # a fresh ownership read: the name may have been reused.
                    break
                self.sleep(2.0 * (attempt + 1))
                continue
            if resp.status_code == 401 and not reminted and method != "DELETE":
                token = self._refresh_token(token)
                reminted = True
                continue
            try:
                raw_doc = resp.json()
            except ValueError:
                if resp.is_success:
                    return 599, {"error": {"message": "invalid JSON response"}}
                raw_doc = {"error": {"message": resp.text[:300]}}
            if resp.is_success and not is_json_object(raw_doc):
                return 599, {"error": {"message": "expected a JSON object"}}
            doc: JsonObject = raw_doc if is_json_object(raw_doc) else {}
            if method != "DELETE" and resp.status_code in _RETRYABLE and attempt < 3:
                if method == "POST" and resp.status_code != 429:
                    return resp.status_code, doc
                if resp.status_code == 429 and _is_permanent_quota_429(doc):
                    return resp.status_code, doc
                self.sleep(5.0 * (attempt + 1))
                continue
            return resp.status_code, doc
        return 599, {"error": {"message": f"network: {failure}"}}

    @staticmethod
    def _parent(project: str, zone: str) -> str:
        return f"{API}/projects/{project}/locations/{zone}"

    def _paginate(self, url: str) -> tuple[int, list[JsonObject]]:
        pages = []
        page = None
        while True:
            status, doc = self._call(
                "GET", url, params={"pageSize": _PAGE_SIZE, **({"pageToken": page} if page else {})}
            )
            if status != 200:
                return status, [doc]
            pages.append(doc)
            if not isinstance(page := doc.get("nextPageToken"), str) or not page:
                return 200, pages

    def list_zones(self, project: str) -> list[str]:
        status, pages = self._paginate(f"{API}/projects/{project}/locations")
        if status != 200:
            raise RuntimeError(f"could not list TPU locations of {project}: {error_text(pages[0]) or status}")
        return sorted(
            {
                z
                for doc in pages
                for loc in doc.get("locations") or []
                if is_json_object(loc) and isinstance(z := loc.get("locationId"), str) and _ZONE.fullmatch(z)
            }
        )

    def offers(self, project: str, zone: str, accelerator_type: str) -> bool | None:
        status, _ = self._call("GET", f"{self._parent(project, zone)}/acceleratorTypes/{accelerator_type}")
        return True if status == 200 else (False if status == 404 else None)

    def create(self, project: str, zone: str, name: str, body: JsonObject) -> tuple[int, JsonObject]:
        return self._call(
            "POST", f"{self._parent(project, zone)}/queuedResources", body=body, params={"queuedResourceId": name}
        )

    def operation(self, name: str) -> tuple[int, JsonObject]:
        return self._call("GET", f"{API}/{name}")

    def get(self, project: str, zone: str, name: str) -> tuple[int, JsonObject]:
        return self._call("GET", f"{self._parent(project, zone)}/queuedResources/{name}")

    def delete(self, project: str, zone: str, name: str) -> tuple[int, JsonObject]:
        return self._call("DELETE", f"{self._parent(project, zone)}/queuedResources/{name}", params={"force": "true"})

    def _names(self, project: str, zone: str, kind: str) -> tuple[int, list[str]]:
        status, pages = self._paginate(f"{self._parent(project, zone)}/{kind}")
        if status != 200:
            return status, []
        return 200, [
            n.rsplit("/", 1)[-1]
            for doc in pages
            for item in doc.get(kind) or []
            if is_json_object(item) and isinstance(n := item.get("name"), str)
        ]

    def list_requests(self, project: str, zone: str) -> tuple[int, list[str]]:
        return self._names(project, zone, "queuedResources")

    def list_nodes(self, project: str, zone: str) -> tuple[int, list[str]]:
        return self._names(project, zone, "nodes")

    def delete_node(self, project: str, zone: str, name: str) -> tuple[int, JsonObject]:
        return self._call("DELETE", f"{self._parent(project, zone)}/nodes/{name}")

    def get_node(self, project: str, zone: str, name: str) -> tuple[int, JsonObject]:
        return self._call("GET", f"{self._parent(project, zone)}/nodes/{name}")


def error_text(doc: JsonObject) -> str:
    return f"{err.get('code', '')} {err.get('message', '')}".strip() if is_json_object(err := doc.get("error")) else ""


def error_code(doc: JsonObject) -> int | None:
    code = err.get("code") if is_json_object(err := doc.get("error")) else None
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def request_name(run_id: str, zone: str) -> str:
    return f"{NAME_PREFIX}{run_id}-{zone}"


def _operation_name(value: object, project: str, zone: str) -> str:
    prefix = f"projects/{project}/locations/{zone}/operations/"
    if not isinstance(value, str) or not value.startswith(prefix) or not _OPERATION_ID.fullmatch(value[len(prefix) :]):
        raise ValueError(f"invalid create operation for {project}/{zone}")
    return value


def _operation_done(doc: JsonObject, operation: str, name: str) -> bool:
    """Only a structurally valid terminal operation can establish refusal."""
    target = f"{operation.rsplit('/operations/', 1)[0]}/queuedResources/{name}"
    done = doc.get("done", False)
    if not isinstance(done, bool) or doc.get("name", operation) != operation or not doc:
        raise ValueError("invalid create operation response")
    for key, field_name in (("metadata", "target"), ("response", "name")):
        if key in doc:
            part = doc[key]
            if not is_json_object(part) or part.get(field_name, target) != target:
                raise ValueError("create operation target mismatch")
    if "error" in doc:
        error = doc["error"]
        metadata = doc.get("metadata")
        if (
            not done
            or doc.get("name") != operation
            or not is_json_object(metadata)
            or metadata.get("target") != target
            or "response" in doc
            or not is_json_object(error)
            or not isinstance(error.get("message", ""), str)
            or not isinstance(details := error.get("details", []), list)
            or not all(is_json_object(detail) for detail in details)
            or (error_code(doc) or 0) not in range(1, 17)
        ):
            raise ValueError("invalid create operation error")
    return done


def request_body(
    *,
    project: str,
    zone: str,
    name: str,
    accelerator_type: str,
    runtime_version: str,
    spot: bool,
    run_id: str,
    enable_external_ips: bool = True,
) -> JsonObject:
    node: JsonObject = {
        "acceleratorType": accelerator_type,
        "runtimeVersion": runtime_version,
        "labels": {RACE_LABEL: run_id},
        **({"networkConfig": {"enableExternalIps": True}} if enable_external_ips else {}),
    }
    body: JsonObject = {
        "tpu": {"nodeSpec": [{"parent": f"projects/{project}/locations/{zone}", "nodeId": name, "node": node}]}
    }
    if spot:
        body["spot"] = {}
    return body


@dataclass
class ZoneResult:
    zone: str
    name: str
    outcome: RaceOutcome = RaceOutcome.RUNNING
    error: str | None = None
    error_code: int | None = None
    accepted_after_s: float | None = None
    granted_after_s: float | None = None
    states: list[tuple[float, str]] = field(default_factory=list)
    kept: bool = False
    cleanup: str | None = None
    submitted: bool = False
    operation: str | None = None

    def document(self) -> JsonObject:
        doc = asdict(self)
        doc["outcome"] = self.outcome.value
        doc["states"] = [[s, st] for s, st in self.states]
        return tp.cast(JsonObject, doc)


@dataclass
class SweepResult:
    leftovers: dict[str, list[str]] = field(default_factory=dict)
    unreadable: dict[str, str] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return not any(self.leftovers.values()) and not self.unreadable

    def document(self) -> JsonObject:
        return {
            "leftovers": {z: names for z, names in self.leftovers.items() if names},
            "unreadable": dict(self.unreadable),
            "clean": self.clean,
        }


@dataclass(frozen=True)
class RaceTiming:
    timeout_s: float = 1800.0
    cleanup_timeout_s: float = 3600.0
    poll_s: float = 10.0
    operation_poll_s: float = 2.0
    stagger_s: float = 0.3


def _race_owner(
    doc: JsonObject, run_id: str, project: str, zone: str, *, accepted: bool = False, node_only: bool = False
) -> bool:
    """Require matching labels unless a successful create backs a state-only adapter."""
    parent = f"projects/{project}/locations/{zone}"
    name = request_name(run_id, zone)
    kind = "nodes" if node_only else "queuedResources"
    if "name" in doc and doc["name"] != f"{parent}/{kind}/{name}":
        return False
    if "labels" in doc:
        labels = doc["labels"]
        if not is_json_object(labels) or labels.get(RACE_LABEL) != run_id:
            return False
    if "tpu" not in doc:
        if "labels" in doc:
            return True
        # A sweep has no create receipt: a name and state alone never suffice.
        return accepted and set(doc) == {"state"}
    tpu = doc["tpu"]
    specs = tpu.get("nodeSpec") if is_json_object(tpu) else None
    if not isinstance(specs, list) or len(specs) != 1 or not is_json_object(specs[0]):
        return False
    if node_only or specs[0].get("parent", parent) != parent or specs[0].get("nodeId", name) != name:
        return False
    node = specs[0].get("node")
    labels = node.get("labels") if is_json_object(node) else None
    return is_json_object(labels) and labels.get(RACE_LABEL) == run_id


class _Cleaner:
    def __init__(
        self,
        api: TpuQueueApi,
        project: str,
        timing: RaceTiming,
        clock: tp.Callable[[], float],
        on_event: tp.Callable[[str, str], None] = lambda z, m: None,
    ):
        self.api = api
        self.project = project
        self.timing = timing
        self.clock = clock
        self.on_event = on_event

    def settle(self, zone: str, run_id: str, operation: str | None, *, accepted: bool) -> str:
        """An absent request is not proof of cancellation while create is outstanding."""
        deadline = self.clock() + self.timing.cleanup_timeout_s
        name = request_name(run_id, zone)
        while True:
            if operation is not None:
                try:
                    status, doc = self.api.operation(operation)
                except OSError:
                    status, doc = 599, {}
                try:
                    done = status == 200 and _operation_done(doc, operation, name)
                except ValueError:
                    done = False
                if done:
                    if doc.get("error"):
                        return "refused"
                    operation = None
                    accepted = True
            try:
                status, doc = self.api.get(self.project, zone, name)
                if status == 404 and self.clock() < deadline:
                    # The list view may catch up first. A hit warrants another
                    # ownership read, but an empty list cannot settle a create.
                    listed, names = self.api.list_requests(self.project, zone)
                    if listed == 200 and name in names and self.clock() < deadline:
                        status, doc = self.api.get(self.project, zone, name)
            except OSError:
                status, doc = 599, {}
            if status == 200:
                confirmed = accepted and operation is None and not isinstance(self.api, TpuQueueRest)
                if not _race_owner(doc, run_id, self.project, zone, accepted=confirmed):
                    return "unverified ownership"
                return self.delete(zone, name, run_id=run_id, accepted=confirmed and set(doc) == {"state"})
            remaining = deadline - self.clock()
            if remaining <= 0:
                return "create not settled"
            time.sleep(min(self.timing.operation_poll_s, remaining))
            if self.clock() >= deadline:
                return "create not settled"

    def delete(self, zone: str, name: str, *, run_id: str, accepted: bool = False) -> str:
        if name != request_name(run_id, zone):
            return "unverified ownership"
        deadline = self.clock() + self.timing.cleanup_timeout_s
        last = ""
        last_state = None
        first = True
        # A name may intermittently disappear while its create is in flight.
        # Only count absence after this cleanup received a successful DELETE.
        submitted = False

        def absent() -> str:
            return "deleted" if submitted else "create not settled"

        def timeout_msg() -> str:
            return f"delete_timeout ({last or 'still present'})"

        while True:
            if not first and self.clock() >= deadline:
                return timeout_msg()
            first = False
            status, doc = self.api.get(self.project, zone, name)
            if status == 404:
                return absent()
            if status != 200 or not _race_owner(doc, run_id, self.project, zone, accepted=accepted):
                return "unverified ownership"
            accepted = accepted and set(doc) == {"state"}
            try:
                status, doc = self.api.delete(self.project, zone, name)
            except OSError as exc:
                # Re-read ownership on retry, including when a DELETE reply was lost.
                last = type(exc).__name__
                time.sleep(self.timing.poll_s)
                continue
            if status == 404:
                return absent()
            if rejected := not 200 <= status < 300:
                last = f"http {status}: {error_text(doc)}"
            else:
                submitted = True
            for _ in range(6):
                if rejected:
                    if self.clock() >= deadline:
                        return timeout_msg()
                    time.sleep(self.timing.poll_s)
                gone, qr_doc = self.api.get(self.project, zone, name)
                if gone == 404:
                    return absent()
                redelete = False
                if (
                    gone == 200
                    and is_json_object(sdoc := qr_doc.get("state"))
                    and isinstance(st := sdoc.get("state"), str)
                ):
                    prev = last_state
                    if st != last_state:
                        last_state = st
                        self.on_event(zone, f"deleting: {st.lower()}")
                    if rejected and st != "PROVISIONING":
                        break
                    if not rejected and st == "SUSPENDED":
                        if prev != "SUSPENDED":
                            break
                        redelete = True
                if not rejected:
                    if self.clock() >= deadline:
                        return timeout_msg()
                    time.sleep(self.timing.poll_s)
                    if redelete:
                        break

    def _delete_node(self, zone: str, name: str, run_id: str) -> None:
        deadline = self.clock() + self.timing.cleanup_timeout_s
        get_node = getattr(self.api, "get_node", None)
        if not callable(get_node):
            return
        accepted = False
        while True:
            status, doc = get_node(self.project, zone, name)
            if status != 200 or not _race_owner(doc, run_id, self.project, zone, node_only=True):
                return
            if not accepted:
                try:
                    status, _ = self.api.delete_node(self.project, zone, name)
                except OSError:
                    status = 599
                if status == 404:
                    return
                accepted = status < 300
            if self.clock() >= deadline:
                return
            time.sleep(self.timing.poll_s)

    def sweep(
        self,
        zones: tp.Iterable[str],
        run_id: str,
        *,
        keep: tp.Collection[str] = (),
        pending: tp.Mapping[str, str | None] | None = None,
    ) -> SweepResult:
        result = SweepResult()
        unresolved = dict(pending or {})
        for zone in sorted(set(zones)):
            name = request_name(run_id, zone)
            try:
                # Recovery takes one operation sample per invocation. Absence
                # (even after a successful operation) cannot settle a create.
                if operation := unresolved.get(zone):
                    try:
                        status, doc = self.api.operation(operation)
                        if status == 200 and _operation_done(doc, operation, name) and doc.get("error"):
                            del unresolved[zone]
                            continue
                    except (OSError, ValueError):
                        pass  # Still try to reconcile by the exact labelled resource.
                # A late resource first visible during verification still needs
                # deletion and a fresh verification, not just a receipt entry.
                for attempt in range(3):
                    left: list[str] = []
                    for kind, lister in (("queuedResource", self.api.list_requests), ("node", self.api.list_nodes)):
                        st, names = lister(self.project, zone)
                        if st != 200:
                            result.unreadable[zone] = f"{kind}s: http {st}"
                            break
                        if kind == "queuedResource" and zone in unresolved and name not in keep:
                            status, doc = self.api.get(self.project, zone, name)
                            if status == 200 and _race_owner(doc, run_id, self.project, zone):
                                if name not in names:
                                    names = [*names, name]
                            else:
                                if name in names:
                                    left.append(f"{kind}/{name}")
                                continue
                        if name in names and name not in keep:
                            left.append(f"{kind}/{name}")
                            if attempt < 2:
                                if kind == "node":
                                    self._delete_node(zone, name, run_id)
                                elif self.delete(zone, name, run_id=run_id) == "deleted":
                                    unresolved.pop(zone, None)
                    result.leftovers[zone] = left
                    if zone in result.unreadable or (attempt and not left):
                        break
            except Exception as exc:
                result.unreadable[zone] = f"{type(exc).__name__}: {exc}"[:500]
        for zone in unresolved:
            result.unreadable.setdefault(zone, "create not settled")
        return result


@dataclass
class RaceReport:
    run_id: str
    project: str
    accelerator_type: str
    spot: bool
    keep_first: bool
    account: str | None
    started_at: float
    zones: list[ZoneResult] = field(default_factory=list)
    not_offered: list[str] = field(default_factory=list)
    unknown_offer: list[str] = field(default_factory=list)
    interrupted: bool = False
    finished_at: float | None = None
    sweep: SweepResult | None = None

    @property
    def kept(self) -> ZoneResult | None:
        return next((z for z in self.zones if z.kept), None)

    @property
    def clean(self) -> bool:
        return (
            not any(z.cleanup not in (None, "deleted", "kept", "refused") for z in self.zones)
            and self.sweep is not None
            and self.sweep.clean
        )

    def document(self) -> JsonObject:
        kept = self.kept
        return {
            **{
                k: getattr(self, k)
                for k in (
                    "run_id",
                    "project",
                    "accelerator_type",
                    "keep_first",
                    "account",
                    "started_at",
                    "finished_at",
                    "interrupted",
                )
            },
            "capacity_class": "spot" if self.spot else "on-demand",
            "raced_zones": [z.zone for z in self.zones],
            "not_offered": list(self.not_offered),
            "unknown_offer": list(self.unknown_offer),
            "zones": [z.document() for z in self.zones],
            "kept": None if kept is None else {"zone": kept.zone, "name": kept.name},
            "sweep": None if self.sweep is None else self.sweep.document(),
            "clean": self.clean,
        }


class TpuRace:
    def __init__(
        self,
        api: TpuQueueApi,
        *,
        project: str,
        accelerator_type: str,
        zones: tp.Sequence[str] = (),
        spot: bool = True,
        keep_first: bool = False,
        enable_external_ips: bool = True,
        runtime_version: str | None = None,
        account: str | None = None,
        timing: RaceTiming = RaceTiming(),
        run_id: str | None = None,
        on_event: tp.Callable[[str, str], None] = lambda z, m: None,
        receipt: Path | None = None,
        clock: tp.Callable[[], float] = time.monotonic,
    ) -> None:
        if not project or not _PROJECT_ID.fullmatch(project):
            raise ValueError(f"{project!r} is not a GCP project id")
        if not _ACCELERATOR.match(accelerator_type):
            raise ValueError(f"{accelerator_type!r} is not a TPU accelerator type such as v6e-8")
        for z in zones:
            if not _ZONE.fullmatch(z):
                raise ValueError(f"{z!r} is not a zone such as us-east5-b")
        if run_id is not None and not _RUN_ID.fullmatch(run_id):
            raise ValueError("run_id must be 8 lowercase hex characters")
        self.api = api
        self.project = project
        self.accelerator_type = accelerator_type
        self.requested_zones = tuple(dict.fromkeys(zones))
        self.spot = spot
        self.keep_first = keep_first
        self.enable_external_ips = enable_external_ips
        self.runtime_version = runtime_version or default_runtime_version(accelerator_type)
        self.timing = timing
        self.on_event = on_event
        self.receipt = receipt
        self.clock = clock
        self.run_id = run_id or secrets.token_hex(4)
        self.report = RaceReport(self.run_id, project, accelerator_type, spot, keep_first, account, time.time())
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._receipt_lock = threading.Lock()
        self._cleaner = _Cleaner(api, project, timing, clock, on_event=on_event)

    def candidate_zones(self) -> list[str]:
        if self.requested_zones:
            return list(self.requested_zones)
        zones = list(dict.fromkeys(self.api.list_zones(self.project)))
        with ThreadPoolExecutor(max_workers=min(32, max(1, len(zones)))) as pool:
            offered = list(pool.map(lambda z: self.api.offers(self.project, z, self.accelerator_type), zones))
        self.report.not_offered = [z for z, a in zip(zones, offered, strict=True) if a is False]
        self.report.unknown_offer = [z for z, a in zip(zones, offered, strict=True) if a is None]
        return [z for z, a in zip(zones, offered, strict=True) if a]

    def write_receipt(self) -> None:
        if self.receipt is None:
            return
        with self._receipt_lock:
            self.receipt.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=self.receipt.parent, encoding="utf-8", delete=False) as tmp:
                path = Path(tmp.name)
                try:
                    tmp.write(json.dumps(self.report.document(), indent=2) + "\n")
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    path.replace(self.receipt)
                finally:
                    path.unlink(missing_ok=True)

    def _claim(self, result: ZoneResult) -> bool:
        with self._lock:
            if not self.keep_first or self.report.interrupted or self.report.kept is not None:
                return False
            result.kept = True
            return True

    def _race_zone(self, index: int, result: ZoneResult) -> None:
        created = False
        uncertain = False
        state_only = not isinstance(self.api, TpuQueueRest)
        pending: str | None = None
        started = self.clock()

        def fail(outcome: RaceOutcome, doc: JsonObject, fallback: str, event_prefix: str) -> None:
            result.outcome = outcome
            result.error = error_text(doc) or fallback
            result.error_code = error_code(doc)
            self.on_event(result.zone, f"{event_prefix}: {result.error}")

        try:
            if self.stop.wait(index * self.timing.stagger_s):
                result.outcome = RaceOutcome.CANCELLED
                return
            body = request_body(
                project=self.project,
                zone=result.zone,
                name=result.name,
                accelerator_type=self.accelerator_type,
                runtime_version=self.runtime_version,
                spot=self.spot,
                run_id=self.run_id,
                enable_external_ips=self.enable_external_ips,
            )
            result.submitted = True
            self.write_receipt()
            started = self.clock()
            uncertain = True
            status, doc = self.api.create(self.project, result.zone, result.name, body)
            if status == 408 or status >= 500:
                return fail(RaceOutcome.ERROR, doc, f"http {status}", "create uncertain")
            if status >= 300:
                uncertain = False
                return fail(RaceOutcome.REJECTED, doc, f"http {status}", "rejected")
            op = doc.get("name")
            # Some in-process adapters use relative operation names.
            if isinstance(op, str) and op.startswith("operations/") and not isinstance(self.api, TpuQueueRest):
                op = f"projects/{self.project}/locations/{result.zone}/{op}"
                doc = {**doc, "name": op}
            pending = _operation_name(op, self.project, result.zone)
            result.operation = pending
            self.write_receipt()
            while not _operation_done(doc, pending, result.name):
                if self.clock() - started >= self.timing.timeout_s or self.stop.wait(self.timing.operation_poll_s):
                    result.outcome = RaceOutcome.CANCELLED if self.stop.is_set() else RaceOutcome.WAITING
                    return
                op_st, doc = self.api.operation(pending)
                if op_st >= 300:
                    if op_st in _RETRYABLE:
                        doc = {"name": pending}
                        continue
                    return fail(RaceOutcome.ERROR, doc, f"operation poll http {op_st}", "operation error")
            pending = None
            if doc.get("error"):
                uncertain = False
                return fail(RaceOutcome.REFUSED, doc, "", "refused")
            created = True
            result.accepted_after_s = round(self.clock() - started, 1)
            # Operation success is not visibility. Until the first successful
            # GET, a timeout followed by a 404 must reconcile, not confirm deletion.
            uncertain = True
            while True:
                st, doc = self.api.get(self.project, result.zone, result.name)
                if st == 404:
                    state = "NOT_FOUND"
                elif st >= 300:
                    state = f"HTTP_{st}"
                elif not _race_owner(doc, self.run_id, self.project, result.zone, accepted=state_only):
                    created = uncertain = False
                    result.cleanup = "unverified ownership"
                    return fail(RaceOutcome.ERROR, {}, "request ownership mismatch", "ownership error")
                else:
                    state_only = set(doc) == {"state"}
                    sdoc = doc.get("state")
                    val = sdoc.get("state") if is_json_object(sdoc) else None
                    state = val if isinstance(val, str) else "UNKNOWN"
                    if state in _ENDED_STATES and is_json_object(sdoc):
                        detail = {k: v for k, v in sdoc.items() if k != "state"}
                        result.error = json.dumps(detail, sort_keys=True)[:500] if detail else None
                if not result.states or result.states[-1][1] != state:
                    result.states.append((round(self.clock() - started, 1), state))
                    self.on_event(result.zone, state.lower())
                if state == "NOT_FOUND":
                    uncertain = True
                elif st == 200:
                    uncertain = False
                if state == "ACTIVE":
                    if self.clock() - started >= self.timing.timeout_s:
                        result.outcome = RaceOutcome.WAITING
                        return
                    result.outcome = RaceOutcome.GRANTED
                    result.granted_after_s = round(self.clock() - started, 1)
                    if self._claim(result):
                        self.on_event(result.zone, f"granted after {result.granted_after_s}s; kept")
                        self.stop.set()
                    else:
                        self.on_event(result.zone, f"granted after {result.granted_after_s}s")
                    return
                if state == "FAILED":
                    result.outcome = RaceOutcome.FAILED
                    return
                if state in _ENDED_STATES:
                    result.outcome = RaceOutcome.SUSPENDED
                    return
                if self.clock() - started >= self.timing.timeout_s:
                    result.outcome = RaceOutcome.WAITING
                    return
                if self.stop.wait(self.timing.poll_s):
                    result.outcome = RaceOutcome.CANCELLED
                    return
        except Exception as exc:
            result.outcome = RaceOutcome.ERROR
            result.error = f"{type(exc).__name__}: {exc}"[:500]
        finally:
            if result.kept:
                result.cleanup = "kept"
            elif created or uncertain:
                try:
                    if uncertain or pending is not None:
                        result.cleanup = self._cleaner.settle(result.zone, self.run_id, pending, accepted=created)
                    else:
                        result.cleanup = self._cleaner.delete(
                            result.zone, result.name, run_id=self.run_id, accepted=state_only
                        )
                except Exception as exc:
                    result.cleanup = f"cleanup error: {type(exc).__name__}: {exc}"[:500]
                self.on_event(result.zone, f"cleanup: {result.cleanup}")
            self.write_receipt()

    def run(self) -> RaceReport:
        zones = self.candidate_zones()
        self.report.zones = [ZoneResult(zone=z, name=request_name(self.run_id, z)) for z in zones]
        self.write_receipt()
        threads = [
            threading.Thread(target=self._race_zone, args=(i, r), name=f"race-{r.zone}")
            for i, r in enumerate(self.report.zones)
        ]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                try:
                    t.join(0.2)
                except KeyboardInterrupt:
                    with self._lock:
                        self.report.interrupted = True
                    self.stop.set()
                    self.on_event(
                        "*", f"interrupted; deleting every request first (or later: eyvan race sweep {self.run_id})"
                    )
        # A rejected create (especially HTTP 409), or an unstarted zone, gives
        # us no authority over an existing request with the same name.
        targets = [
            r.zone for r in self.report.zones if r.cleanup == "deleted" or (r.cleanup or "").startswith("delete_timeout")
        ]
        self.report.sweep = self._cleaner.sweep(targets, self.run_id)
        for result in self.report.zones:
            if result.cleanup not in (None, "kept", "refused") and result.zone not in targets:
                self.report.sweep.unreadable[result.zone] = result.cleanup
        self.report.finished_at = time.time()
        self.write_receipt()
        return self.report


def sweep_race(
    api: TpuQueueApi,
    *,
    project: str,
    zones: tp.Iterable[str],
    run_id: str,
    keep: tp.Collection[str] = (),
    pending: tp.Mapping[str, str | None] | None = None,
    timing: RaceTiming = RaceTiming(),
    on_event: tp.Callable[[str, str], None] = lambda z, m: None,
) -> SweepResult:
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("a race id is 8 lowercase hex characters")
    zones = tuple(zones)
    if not _PROJECT_ID.fullmatch(project) or any(not _ZONE.fullmatch(zone) for zone in zones):
        raise ValueError("invalid race project or zone")
    for zone, operation in (pending or {}).items():
        if operation is not None:
            _operation_name(operation, project, zone)
    return _Cleaner(api, project, timing, time.monotonic, on_event=on_event).sweep(
        zones, run_id, keep=keep, pending=pending
    )


def default_receipt(run_id: str) -> Path:
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("a race id is 8 lowercase hex characters")
    return RECEIPT_DIRECTORY.expanduser() / f"{run_id}.json"


@dataclass
class RaceRecovery:
    run_id: str
    project: str
    zones: list[str]
    account: str | None
    keep: set[str] = field(default_factory=set)
    pending: dict[str, str | None] = field(default_factory=dict)


def load_recovery(
    run_id: str | None, path: Path | None, project: str | None, zones: tp.Sequence[str], *, include_kept: bool
) -> RaceRecovery:
    """Validate the entire receipt before making any calls with its credentials or targets."""
    if path is None and run_id is None:
        raise ValueError("pass RUN_ID or --receipt PATH")
    source = path or default_receipt(run_id or "")
    try:
        if not source.is_file():
            if path is not None or source.exists() or source.is_symlink():
                raise ValueError(f"receipt not found or not a file at {source}")
            rec = None
        else:
            rec = json.loads(source.read_text("utf-8"))
            if not is_json_object(rec):
                raise ValueError("must be a JSON object")
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError(f"could not read receipt at {source}: {exc}") from exc

    rid = run_id if run_id is not None else (rec or {}).get("run_id")
    target = project if project is not None else (rec or {}).get("project")
    if not isinstance(rid, str) or not _RUN_ID.fullmatch(rid):
        raise ValueError("a race id is 8 lowercase hex characters")
    if not isinstance(target, str) or not _PROJECT_ID.fullmatch(target):
        raise ValueError("pass a valid --project (or --receipt PATH)")
    if any(not _ZONE.fullmatch(zone) for zone in zones):
        raise ValueError("invalid race zone")
    if rec is None:
        return RaceRecovery(rid, target, list(zones), None)
    if rec.get("run_id") != rid or rec.get("project") != target:
        raise ValueError("receipt run_id or project mismatch")
    account = rec.get("account")
    if account is not None and (not isinstance(account, str) or not account or not account.isprintable()):
        raise ValueError("invalid receipt account")
    recovery = RaceRecovery(rid, target, list(zones), account)
    rows = rec.get("zones", [])
    if not isinstance(rows, list):
        raise ValueError("invalid receipt zones")
    seen: set[str] = set()
    for row in rows:
        if not is_json_object(row):
            raise ValueError("invalid receipt zone record")
        zone = row.get("zone")
        if not isinstance(zone, str) or not _ZONE.fullmatch(zone) or zone in seen:
            raise ValueError("invalid or duplicate receipt zone")
        seen.add(zone)
        name = request_name(rid, zone)
        if row.get("name", name) != name:
            raise ValueError("receipt request name mismatch")
        operation = row.get("operation")
        if operation is not None:
            operation = _operation_name(operation, target, zone)
        submitted = row.get("submitted")
        if "submitted" in row and not isinstance(submitted, bool):
            raise ValueError("invalid submission intent")
        if (submitted is not None or operation is not None) and "name" not in row:
            raise ValueError("missing receipt request name")
        outcome, cleanup = row.get("outcome"), row.get("cleanup")
        if outcome is not None and outcome not in tuple(RaceOutcome):
            raise ValueError("invalid receipt outcome")
        if cleanup is not None and not isinstance(cleanup, str):
            raise ValueError("invalid receipt cleanup")
        accepted = row.get("accepted_after_s") is not None
        if submitted is False and (operation or accepted or cleanup or row.get("kept")):
            raise ValueError("unsubmitted zone has creation evidence")
        if "kept" in row and not isinstance(row["kept"], bool):
            raise ValueError("invalid receipt kept flag")
        if row.get("kept") is True or cleanup == "kept":
            if not include_kept:
                recovery.keep.add(name)
        elif (
            submitted is False
            or outcome == RaceOutcome.REFUSED
            or cleanup == "refused"
            or (outcome == RaceOutcome.REJECTED and cleanup is None)
        ):
            # Never sweep a name collision, even with --include-kept.
            recovery.keep.add(name)
        elif cleanup != "deleted" and (submitted or operation or outcome or cleanup or accepted):
            # Includes older receipts written before the submission fields existed.
            recovery.pending[zone] = operation

    raced = rec.get("raced_zones", sorted(seen))
    if not isinstance(raced, list) or not raced or any(not isinstance(z, str) or not _ZONE.fullmatch(z) for z in raced):
        raise ValueError("invalid raced_zones in receipt")
    if len(set(raced)) != len(raced) or (seen and set(raced) != seen) or not set(zones).issubset(raced):
        raise ValueError("race zones do not match receipt")
    recovery.zones = list(zones or raced)
    kept = rec.get("kept")
    if kept is not None:
        if (
            not is_json_object(kept)
            or kept.get("zone") not in raced
            or kept.get("name") != request_name(rid, kept["zone"])
        ):
            raise ValueError("invalid kept resource in receipt")
        if not include_kept:
            recovery.keep.add(kept["name"])
    return recovery


__all__ = (
    "API",
    "NAME_PREFIX",
    "RACE_LABEL",
    "RaceOutcome",
    "RaceReport",
    "RaceTiming",
    "SweepResult",
    "TpuQueueApi",
    "TpuQueueRest",
    "TpuRace",
    "ZoneResult",
    "default_receipt",
    "gcloud_token",
    "load_recovery",
    "request_body",
    "request_name",
    "sweep_race",
)
