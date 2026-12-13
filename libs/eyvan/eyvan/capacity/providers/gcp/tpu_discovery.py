# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only inventory of Cloud TPU VMs visible to the operator's gcloud identity."""

from __future__ import annotations

import json
import os
import stat
import threading
import time
import typing as tp
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from eyvan._internal.workspace import create_private_directory
from eyvan.capacity.providers.gcp.tpu_nodes import (
    TpuApiError,
    TpuNode,
    TpuNodeApi,
    TpuNodeParseError,
    attach_fleet_name,
)

INDEX_VERSION = 1
DEFAULT_MAX_AGE_S = 600.0
DEFAULT_CONCURRENCY = 8
DEFAULT_REFRESH_INTERVAL_S = 300.0
_MAX_INDEX_BYTES = 4 * 1024 * 1024


def default_index_path() -> Path:
    return Path("~/.eyvan/attached/discovered.json").expanduser()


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

    @classmethod
    def from_node(cls, node: TpuNode) -> DiscoveredTpu:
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
        )


@dataclass(frozen=True, slots=True)
class DiscoverySnapshot:
    discovered_at: float
    tpus: tuple[DiscoveredTpu, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)
    projects: tuple[str, ...] = ()
    account: str | None = None

    def age_s(self, now: float | None = None) -> float:
        return max(0.0, (time.time() if now is None else now) - self.discovered_at)

    def resolve(self, name: str) -> DiscoveredTpu | None:
        if (hit := next((t for t in self.tpus if t.fleet == name), None)) is not None:
            return hit
        by_name = [t for t in self.tpus if t.name == name]
        return by_name[0] if len(by_name) == 1 else None

    def ambiguous(self, name: str) -> tuple[DiscoveredTpu, ...]:
        matches = tuple(t for t in self.tpus if t.name == name)
        return matches if len(matches) > 1 else ()

    def as_document(self) -> dict[str, tp.Any]:
        return {
            "version": INDEX_VERSION,
            "discovered_at": self.discovered_at,
            "projects": list(self.projects),
            "tpus": [asdict(t) for t in self.tpus],
            "skipped": dict(self.skipped),
            "account": self.account,
        }

    @classmethod
    def from_document(cls, doc: object) -> DiscoverySnapshot:
        if not isinstance(doc, dict) or doc.get("version") != INDEX_VERSION:
            raise ValueError("unsupported TPU discovery index")
        if not isinstance(raw := doc.get("tpus"), list):
            raise ValueError("TPU discovery index has no TPU list")
        if not isinstance(ts := doc.get("discovered_at"), (int, float)):
            raise ValueError("TPU discovery index has no timestamp")
        skipped = doc.get("skipped")
        projects = doc.get("projects")
        account = doc.get("account")
        return cls(
            discovered_at=float(ts),
            tpus=tuple(DiscoveredTpu(**i) for i in raw if isinstance(i, dict)),
            skipped={str(k): str(v) for k, v in skipped.items()} if isinstance(skipped, dict) else {},
            projects=tuple(str(p) for p in projects) if isinstance(projects, list) else (),
            account=account if isinstance(account, str) and account else None,
        )


def _skip_reason(exc: Exception) -> str:
    text = str(exc)
    if "has not been used" in text or "is disabled" in text or "SERVICE_DISABLED" in text:
        return "Cloud TPU API is not enabled"
    if isinstance(exc, TpuApiError) and exc.status == 403:
        return "no permission to list TPU nodes"
    return text[:300]


def discover(
    api: TpuNodeApi | None = None,
    *,
    projects: tp.Sequence[str] | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    clock: tp.Callable[[], float] = time.time,
) -> DiscoverySnapshot:
    api = api if api is not None else TpuNodeApi()
    pids = tuple(projects) if projects is not None else tuple(p.project_id for p in api.list_projects())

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
                tpus.extend(DiscoveredTpu.from_node(n) for n in nodes)
    tpus.sort(key=lambda t: (t.project, t.zone, t.name))
    acct = api.account() if callable(getattr(type(api), "account", None)) else None
    return DiscoverySnapshot(clock(), tuple(tpus), skipped, pids, acct)


@dataclass
class DiscoveryIndex:
    path: Path = field(default_factory=default_index_path)
    api: TpuNodeApi | None = None

    def load(self) -> DiscoverySnapshot | None:
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return None
        try:
            with os.fdopen(fd, "r") as stream:
                meta = os.fstat(stream.fileno())
                if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid():
                    return None
                text = stream.read(_MAX_INDEX_BYTES + 1)
            return None if len(text) > _MAX_INDEX_BYTES else DiscoverySnapshot.from_document(json.loads(text))
        except (OSError, ValueError, TypeError):
            return None

    def save(self, snapshot: DiscoverySnapshot) -> None:
        create_private_directory(self.path.parent)
        tmp = self.path.with_name(f".{self.path.name}-{uuid.uuid4().hex}")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(snapshot.as_document(), stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def refresh(self, api: TpuNodeApi | None = None, **kwargs: tp.Any) -> DiscoverySnapshot:
        snap = discover(api if api is not None else self.api, **kwargs)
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

    def run() -> None:
        try:
            index.refresh()
        except Exception:
            return

    thread = threading.Thread(target=run, name="eyvan-tpu-discovery", daemon=True)
    thread.start()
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
    "DiscoveryIndex",
    "DiscoverySnapshot",
    "PeriodicDiscovery",
    "default_index_path",
    "discover",
    "refresh_in_background",
)
