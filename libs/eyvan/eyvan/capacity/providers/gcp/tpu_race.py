# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Concurrent multi-zone Cloud TPU queued-resource race with guaranteed cleanup sweep."""

from __future__ import annotations

import json
import re
import secrets
import subprocess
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
                self.sleep(2.0 * (attempt + 1))
                continue
            if resp.status_code == 401 and not reminted:
                token = self._refresh_token(token)
                reminted = True
                continue
            try:
                raw_doc = resp.json() if resp.content else {}
            except ValueError:
                raw_doc = {"error": {"message": resp.text[:300]}}
            doc: JsonObject = raw_doc if is_json_object(raw_doc) else {}
            if resp.status_code in _RETRYABLE and attempt < 3:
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
                if is_json_object(loc) and isinstance(z := loc.get("locationId"), str) and _ZONE.match(z)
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

    def delete(self, zone: str, name: str) -> str:
        deadline = self.clock() + self.timing.cleanup_timeout_s
        last = ""
        last_state = None
        first = True

        def timeout_msg() -> str:
            return f"delete_timeout ({last or 'still present'})"

        while True:
            if not first and self.clock() >= deadline:
                return timeout_msg()
            first = False
            status, doc = self.api.delete(self.project, zone, name)
            if status == 404:
                return "deleted"
            if rejected := status >= 300:
                last = f"http {status}: {error_text(doc)}"
            for _ in range(6):
                if rejected:
                    if self.clock() >= deadline:
                        return timeout_msg()
                    time.sleep(self.timing.poll_s)
                gone, qr_doc = self.api.get(self.project, zone, name)
                if gone == 404:
                    return "deleted"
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

    def _delete_node(self, zone: str, name: str) -> None:
        deadline = self.clock() + self.timing.cleanup_timeout_s
        if self.api.delete_node(self.project, zone, name)[0] == 404:
            return
        get_node = getattr(self.api, "get_node", None)
        while True:
            if callable(get_node):
                if get_node(self.project, zone, name)[0] == 404:
                    return
            else:
                st, cur = self.api.list_nodes(self.project, zone)
                if st == 200 and name not in cur:
                    return
            if self.clock() >= deadline:
                return
            time.sleep(self.timing.poll_s)

    def sweep(self, zones: tp.Iterable[str], run_id: str, *, keep: tp.Collection[str] = ()) -> SweepResult:
        prefix = f"{NAME_PREFIX}{run_id}-"
        result = SweepResult()
        for zone in sorted(set(zones)):
            for label, lister, deleter in (
                ("queued resources", self.api.list_requests, self.delete),
                ("nodes", self.api.list_nodes, self._delete_node),
            ):
                st, names = lister(self.project, zone)
                if st != 200:
                    result.unreadable[zone] = f"{label}: http {st}"
                    break
                for n in names:
                    if n.startswith(prefix) and n not in keep:
                        deleter(zone, n)
            else:
                left: list[str] = []
                for kind, lister in (("queuedResource", self.api.list_requests), ("node", self.api.list_nodes)):
                    st, names = lister(self.project, zone)
                    if st != 200:
                        result.unreadable[zone] = f"{kind}s: http {st}"
                        break
                    left.extend(f"{kind}/{n}" for n in names if n.startswith(prefix) and n not in keep)
                result.leftovers[zone] = left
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
            not any(z.cleanup not in (None, "deleted", "kept") for z in self.zones)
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
            if not _ZONE.match(z):
                raise ValueError(f"{z!r} is not a zone such as us-east5-b")
        if run_id is not None and not _RUN_ID.match(run_id):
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
        zones = self.api.list_zones(self.project)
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
            tmp = self.receipt.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.report.document(), indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.receipt)

    def _claim(self, result: ZoneResult) -> bool:
        with self._lock:
            if not self.keep_first or self.report.interrupted or self.report.kept is not None:
                return False
            result.kept = True
            return True

    def _race_zone(self, index: int, result: ZoneResult) -> None:
        created = False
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
            started = self.clock()
            status, doc = self.api.create(self.project, result.zone, result.name, body)
            if status == 409:
                created = True
                doc = {"done": True}
            elif status >= 300:
                return fail(RaceOutcome.REJECTED, doc, f"http {status}", "rejected")
            created = True
            op = doc.get("name")
            while isinstance(op, str) and not doc.get("done"):
                if self.clock() - started >= self.timing.timeout_s or self.stop.wait(self.timing.operation_poll_s):
                    result.outcome = RaceOutcome.CANCELLED if self.stop.is_set() else RaceOutcome.WAITING
                    return
                op_st, doc = self.api.operation(op)
                if op_st >= 300:
                    if op_st in _RETRYABLE or op_st == 599:
                        doc = {}
                        continue
                    return fail(RaceOutcome.ERROR, doc, f"operation poll http {op_st}", "operation error")
            if doc.get("error"):
                return fail(RaceOutcome.REFUSED, doc, "", "refused")
            result.accepted_after_s = round(self.clock() - started, 1)
            while True:
                st, doc = self.api.get(self.project, result.zone, result.name)
                if st == 404:
                    state = "NOT_FOUND"
                elif st >= 300:
                    state = f"HTTP_{st}"
                else:
                    sdoc = doc.get("state")
                    val = sdoc.get("state") if is_json_object(sdoc) else None
                    state = val if isinstance(val, str) else "UNKNOWN"
                    if state in _ENDED_STATES and is_json_object(sdoc):
                        detail = {k: v for k, v in sdoc.items() if k != "state"}
                        result.error = json.dumps(detail, sort_keys=True)[:500] if detail else None
                if not result.states or result.states[-1][1] != state:
                    result.states.append((round(self.clock() - started, 1), state))
                    self.on_event(result.zone, state.lower())
                if state == "ACTIVE":
                    result.outcome = RaceOutcome.GRANTED
                    result.granted_after_s = round(self.clock() - started, 1)
                    if self._claim(result):
                        self.on_event(result.zone, f"granted after {result.granted_after_s}s; kept")
                        self.stop.set()
                    else:
                        self.on_event(result.zone, f"granted after {result.granted_after_s}s")
                    return
                if state in {"FAILED", "NOT_FOUND"}:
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
            elif created:
                result.cleanup = self._cleaner.delete(result.zone, result.name)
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
        kept = self.report.kept
        self.report.sweep = self._cleaner.sweep(zones, self.run_id, keep=() if kept is None else (kept.name,))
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
    timing: RaceTiming = RaceTiming(),
    on_event: tp.Callable[[str, str], None] = lambda z, m: None,
) -> SweepResult:
    if not _RUN_ID.match(run_id):
        raise ValueError("a race id is 8 lowercase hex characters")
    return _Cleaner(api, project, timing, time.monotonic, on_event=on_event).sweep(zones, run_id, keep=keep)


def default_receipt(run_id: str) -> Path:
    return RECEIPT_DIRECTORY.expanduser() / f"{run_id}.json"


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
    "request_body",
    "request_name",
    "sweep_race",
)
