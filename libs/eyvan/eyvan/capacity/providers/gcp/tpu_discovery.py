# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only inventory of Cloud TPU VMs visible to the operator's enabled gcloud logins."""

from __future__ import annotations

import json
import re
import threading
import time
import typing as tp
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from pydantic import Field, TypeAdapter

from eyvan._internal.owner_only_store import OwnerOnlyFileStore
from eyvan.capacity.providers.gcp.tpu_nodes import (
    GCLOUD_ACCOUNT_PATTERN,
    TpuApiError,
    TpuNode,
    TpuNodeApi,
    TpuNodeParseError,
    attach_fleet_name,
    gcloud_accounts,
)

INDEX_VERSION = 1
DEFAULT_MAX_AGE_S = 600.0
DEFAULT_CONCURRENCY = 8
DEFAULT_REFRESH_INTERVAL_S = 300.0
_MAX_INDEX_BYTES = 4 * 1024 * 1024
_Account = tp.Annotated[str, Field(pattern=GCLOUD_ACCOUNT_PATTERN)]
_ENABLED_ACCOUNTS = TypeAdapter(tuple[_Account, ...])
_FLEET_HASH_SUFFIX = re.compile(r"-[0-9a-f]{8}$")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def fleet_name_stem(fleet: str) -> str:
    """Return a deterministic fleet name without its trailing ``-<8hex>`` suffix."""
    cleaned = fleet.strip().lower()
    return _FLEET_HASH_SUFFIX.sub("", cleaned)


def tpu_lookup_stem(name: str) -> str:
    """Normalize a TPU or fleet identifier for dash/underscore-tolerant matching."""
    cleaned = fleet_name_stem(name)
    if cleaned.startswith("tpu-"):
        cleaned = cleaned[4:]
    return _NON_ALNUM.sub("-", cleaned).strip("-")


def tpu_match_rank(target: str, fleet: str, *, name: str | None = None) -> int | None:
    """Rank exact fleet and node identities ahead of hashless aliases. Never loosen a pinned hash."""
    needle = target.strip().lower()
    if not needle:
        return None
    if fleet.lower() == needle:
        return 0
    if name is not None and name.lower() == needle:
        return 1
    if _FLEET_HASH_SUFFIX.search(needle):
        return None
    if fleet_name_stem(fleet) == needle:
        return 2
    if (stem := tpu_lookup_stem(needle)) and tpu_lookup_stem(fleet) == stem:
        return 3
    return None


def default_index_path() -> Path:
    return Path("~/.eyvan/attached/discovered.json").expanduser()


@dataclass(frozen=True, slots=True)
class DiscoveryAccount:
    account: _Account
    active: bool = False
    enabled: bool = True
    projects: tuple[str, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True, slots=True)
class DiscoveredTpu:
    fleet: str
    project: str
    zone: str
    name: str
    node_id: str
    accelerator_type: str
    capacity_class: str
    state: str
    hosts: int
    accounts: tuple[_Account, ...] = ()

    @classmethod
    def from_node(cls, node: TpuNode, account: str | None = None) -> DiscoveredTpu:
        return cls(
            attach_fleet_name(project=node.project, zone=node.zone, name=node.name),
            node.project,
            node.zone,
            node.name,
            node.node_id,
            node.accelerator_type,
            node.capacity_class.value,
            node.state,
            len(node.hosts),
            (account,) if account else (),
        )


@dataclass(frozen=True, slots=True)
class DiscoverySnapshot:
    discovered_at: float
    tpus: tuple[DiscoveredTpu, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)
    projects: tuple[str, ...] = ()
    account: _Account | None = None
    accounts: tuple[DiscoveryAccount, ...] = ()

    def age_s(self, now: float | None = None) -> float:
        return max(0.0, (time.time() if now is None else now) - self.discovered_at)

    def candidates(self, name: str, *, zone: str | None = None) -> tuple[DiscoveredTpu, ...]:
        zone_filter = (zone or "").strip().lower()
        ranked: dict[int, list[DiscoveredTpu]] = {}
        for node in self.tpus:
            if zone_filter and node.zone.lower() != zone_filter:
                continue
            if (rank := tpu_match_rank(name, node.fleet, name=node.name)) is not None:
                ranked.setdefault(rank, []).append(node)
        return tuple(ranked[min(ranked)]) if ranked else ()

    def resolve(self, name: str, *, zone: str | None = None) -> DiscoveredTpu | None:
        matches = self.candidates(name, zone=zone)
        return matches[0] if len(matches) == 1 else None

    def ambiguous(self, name: str, *, zone: str | None = None) -> tuple[DiscoveredTpu, ...]:
        matches = self.candidates(name, zone=zone)
        return matches if len(matches) > 1 else ()

    def resolve_by_shape(
        self,
        accelerator_type: str,
        *,
        zone: str | None = None,
        capacity_class: str | None = None,
        preferred_project: str | None = None,
    ) -> tuple[DiscoveredTpu, ...]:
        """Return READY discovered TPUs matching ``accelerator_type`` (preferred project first)."""
        accel = accelerator_type.strip().lower()
        if not accel:
            return ()
        zone_filter = zone.strip().lower() if isinstance(zone, str) and zone.strip() else None
        class_filter = (
            capacity_class.strip().lower() if isinstance(capacity_class, str) and capacity_class.strip() else None
        )
        matches = [
            t
            for t in self.tpus
            if t.state == "READY"
            and t.accelerator_type.lower() == accel
            and (zone_filter is None or t.zone.lower() == zone_filter)
            and (class_filter is None or t.capacity_class.lower() == class_filter)
        ]
        if not matches:
            return ()
        pref = (
            preferred_project.strip().lower()
            if isinstance(preferred_project, str) and preferred_project.strip()
            else None
        )
        if pref is not None:
            preferred = [t for t in matches if t.project.lower() == pref]
            if preferred:
                matches = preferred
        matches.sort(key=lambda t: (t.project, t.zone, t.name))
        return tuple(matches)

    def as_document(self) -> dict[str, tp.Any]:
        return {"version": INDEX_VERSION, **_SNAPSHOT.dump_python(self, mode="json")}

    @classmethod
    def from_document(cls, doc: object) -> DiscoverySnapshot:
        if not isinstance(doc, dict) or doc.get("version") != INDEX_VERSION:
            raise ValueError("unsupported TPU discovery index")
        if not isinstance(doc.get("tpus"), list):
            raise ValueError("TPU discovery index has no TPU list")
        snapshot = _SNAPSHOT.validate_python(doc)
        if "accounts" not in doc and snapshot.account is not None:
            # Version 1 originally recorded a single login for the whole inventory.
            account = DiscoveryAccount(
                snapshot.account, active=True, projects=snapshot.projects, skipped=snapshot.skipped
            )
            nodes = tuple(replace(node, accounts=(account.account,)) for node in snapshot.tpus)
            return replace(snapshot, accounts=(account,), tpus=nodes)
        return snapshot

    @classmethod
    def merged(cls, timestamp: float, accounts: tuple[DiscoveryAccount, ...], tpus: tp.Iterable[DiscoveredTpu]):
        """Union physical nodes, preserving login order and per-login failures."""
        nodes: dict[tuple[str, str, str], DiscoveredTpu] = {}
        for node in tpus:
            key = node.project, node.zone, node.name
            previous = nodes.get(key)
            if previous is not None:
                node = replace(previous, accounts=tuple(dict.fromkeys((*previous.accounts, *node.accounts))))
            nodes[key] = node
        projects = {p for a in accounts for p in a.projects}
        readable = {p for a in accounts for p in a.projects if p not in a.skipped}
        skipped = {p: reason for a in accounts for p, reason in a.skipped.items() if p not in readable}
        active = next((a.account for a in accounts if a.active), None)
        return cls(timestamp, tuple(nodes[k] for k in sorted(nodes)), skipped, tuple(sorted(projects)), active, accounts)

    def selected(self, enabled: frozenset[str] | None) -> DiscoverySnapshot | None:
        """Apply a newer selection even to an old or concurrently written index."""
        if enabled is None:
            return self
        if not self.accounts:
            return self if self.account in enabled or not self.tpus else None
        if all(a.enabled == (a.account in enabled) for a in self.accounts):
            return self
        accounts = tuple(
            a if a.enabled == (a.account in enabled) else DiscoveryAccount(a.account, a.active, a.account in enabled)
            for a in self.accounts
        )
        nodes = (
            replace(t, accounts=names) for t in self.tpus if (names := tuple(n for n in t.accounts if n in enabled))
        )
        # A new login may have no rows yet. Mark the view stale until we have scanned it.
        return self.merged(0.0, accounts, nodes)


_SNAPSHOT = TypeAdapter(DiscoverySnapshot)


def _skip_reason(exc: Exception) -> str:
    text = str(exc)
    if "has not been used" in text or "is disabled" in text or "SERVICE_DISABLED" in text:
        return "Cloud TPU API is not enabled"
    if isinstance(exc, TpuApiError) and exc.status == 403:
        return "no permission to list TPU nodes"
    # gcloud's token-minting errors can contain private diagnostics. Never cache them.
    return "could not list TPU nodes"


def discover(
    api: TpuNodeApi | None = None,
    *,
    projects: tp.Sequence[str] | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    clock: tp.Callable[[], float] = time.time,
) -> DiscoverySnapshot:
    api = api if api is not None else TpuNodeApi()
    pids = tuple(projects) if projects is not None else tuple(p.project_id for p in api.list_projects())
    acct = api.account() if callable(getattr(type(api), "account", None)) else None

    def list_one(project: str) -> tuple[str, tuple[TpuNode, ...] | None, str | None]:
        try:
            nodes, unreachable = api.list_nodes(project)
        except (TpuApiError, TpuNodeParseError, ValueError) as exc:
            return project, None, _skip_reason(exc)
        return project, nodes, f"unreachable locations: {', '.join(unreachable)}" if unreachable else None

    tpus: list[DiscoveredTpu] = []
    skipped: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(pids) or 1))) as pool:
        for proj, nodes, note in pool.map(list_one, pids):
            if nodes is None:
                skipped[proj] = note or "unreadable"
            else:
                if note:
                    skipped[proj] = note
                tpus.extend(DiscoveredTpu.from_node(n, acct) for n in nodes)
    tpus.sort(key=lambda t: (t.project, t.zone, t.name))
    # A scoped CLI sync also writes this index. Keep its explicit login usable
    # for previews and quota reads, without assuming it is the gcloud default.
    accounts = (DiscoveryAccount(acct, projects=pids, skipped=skipped),) if acct else ()
    return DiscoverySnapshot(clock(), tuple(tpus), skipped, pids, acct, accounts)


def discover_accounts(
    enabled: frozenset[str] | None = None,
    *,
    projects: tp.Sequence[str] | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    clock: tp.Callable[[], float] = time.time,
) -> DiscoverySnapshot:
    logins = gcloud_accounts()
    selected = logins.keys() if enabled is None else logins.keys() & enabled
    workers = max(1, min(len(selected), 4, concurrency))

    def scan(email: str) -> tuple[DiscoveryAccount, tuple[DiscoveredTpu, ...]]:
        account = DiscoveryAccount(email, active=logins[email], enabled=email in selected)
        if not account.enabled:
            return account, ()
        try:
            api = TpuNodeApi.for_account(email)
            snapshot = discover(api, projects=projects, concurrency=concurrency // workers)
        except (TpuApiError, ValueError, OSError):
            return replace(account, error="Could not list projects. Check this account's gcloud sign-in and access."), ()
        return replace(account, projects=snapshot.projects, skipped=snapshot.skipped), snapshot.tpus

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(scan, logins))
    return DiscoverySnapshot.merged(clock(), tuple(a for a, _ in results), (t for _, ts in results for t in ts))


@dataclass
class DiscoveryIndex:
    path: Path = field(default_factory=default_index_path)
    api: TpuNodeApi | None = None
    _scan_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    @property
    def preferences_path(self) -> Path:
        return self.path.with_suffix(".accounts.json")

    @staticmethod
    def _store(path: Path) -> OwnerOnlyFileStore:
        return OwnerOnlyFileStore(
            path,
            error_type=ValueError,
            file_label="TPU discovery data",
            directory_label="TPU discovery directory",
            max_bytes=_MAX_INDEX_BYTES,
        )

    def _enabled_accounts(self) -> frozenset[str] | None:
        try:
            raw = self._store(self.preferences_path).read_bytes()
        except FileNotFoundError:
            return None
        return frozenset(_ENABLED_ACCOUNTS.validate_json(raw))

    def set_enabled_accounts(self, names: tp.Sequence[str]) -> None:
        snapshot = self.load()
        known = {a.account for a in snapshot.accounts} if snapshot else set()
        if len(set(names)) != len(names) or not known.issuperset(names):
            raise ValueError("Select only signed-in gcloud accounts, without duplicates.")
        store = self._store(self.preferences_path)
        store.prepare_parent_directory()
        store.replace_atomically(json.dumps(sorted(names)).encode())

    def load(self) -> DiscoverySnapshot | None:
        try:
            snapshot = DiscoverySnapshot.from_document(json.loads(self._store(self.path).read_bytes()))
            return snapshot.selected(self._enabled_accounts())
        except (OSError, ValueError, TypeError):
            return None

    def save(self, snapshot: DiscoverySnapshot) -> None:
        store = self._store(self.path)
        store.prepare_parent_directory()
        store.replace_atomically(json.dumps(snapshot.as_document(), sort_keys=True).encode())

    def refresh(self, api: TpuNodeApi | None = None, **kwargs: tp.Any) -> DiscoverySnapshot:
        api = api if api is not None else self.api
        if api is not None:
            snap = discover(api, **kwargs)
        else:
            snap = discover_accounts(self._enabled_accounts(), **kwargs)
            # A user may have disabled a login while requests were in flight.
            snap = snap.selected(self._enabled_accounts()) or DiscoverySnapshot(0.0)
        self.save(snap)
        return snap

    def fresh(self, *, max_age_s: float = DEFAULT_MAX_AGE_S, api: TpuNodeApi | None = None) -> DiscoverySnapshot:
        saved = self.load()
        return saved if saved is not None and saved.age_s() <= max_age_s else self.refresh(api)


def refresh_in_background(
    index: DiscoveryIndex | None = None, *, max_age_s: float = DEFAULT_MAX_AGE_S
) -> threading.Thread | None:
    index = index if index is not None else DiscoveryIndex()
    if (saved := index.load()) is not None and saved.age_s() <= max_age_s:
        return None
    # Polling tabs must not each start a new multi-account scan. A selection
    # changed in flight is applied on save and leaves the index stale for retry.
    if not index._scan_lock.acquire(blocking=False):
        return None

    def run() -> None:
        try:
            index.refresh()
        except Exception:
            return
        finally:
            index._scan_lock.release()

    thread = threading.Thread(target=run, name="eyvan-tpu-discovery", daemon=True)
    try:
        thread.start()
    except RuntimeError:
        index._scan_lock.release()
        raise
    return thread


class PeriodicDiscovery:
    def __init__(
        self,
        index: DiscoveryIndex | None = None,
        *,
        interval_s: float = DEFAULT_REFRESH_INTERVAL_S,
        on_error: tp.Callable[[Exception], None] | None = None,
    ) -> None:
        if not interval_s > 0:
            raise ValueError("interval_s must be positive")
        self.index = index if index is not None else DiscoveryIndex()
        self.interval_s = interval_s
        self.on_error = on_error
        self.passes = 0
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="eyvan-tpu-discovery-periodic", daemon=True)
            self._thread.start()

    def stop(self, timeout: float | None = 0.0) -> None:
        self._stop.set()
        if self._thread is not None and timeout:
            self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                with self.index._scan_lock:
                    if self._stop.is_set():
                        return
                    self.index.refresh()
            except Exception as exc:
                if self.on_error is not None:
                    self.on_error(exc)
            self.passes += 1
            if self._stop.wait(self.interval_s):
                return


__all__ = (
    "DEFAULT_MAX_AGE_S",
    "DEFAULT_REFRESH_INTERVAL_S",
    "DiscoveredTpu",
    "DiscoveryAccount",
    "DiscoveryIndex",
    "DiscoverySnapshot",
    "PeriodicDiscovery",
    "default_index_path",
    "discover",
    "discover_accounts",
    "fleet_name_stem",
    "refresh_in_background",
    "tpu_lookup_stem",
    "tpu_match_rank",
)
