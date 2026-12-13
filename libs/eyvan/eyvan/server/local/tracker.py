# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Owner-only supervision of the optional, rebuildable local run tracker."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import signal
import stat
import sys
import time
import typing as tp
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

from eyvan.server.local import daemon

DEFAULT_TRACKER_DIRECTORY = Path("~/.eyvan/tracker")
DEFAULT_TRACKING_STORE = Path("~/.eyvan/tracking")
_RECORD_FIELDS = frozenset({"url", "pid", "store", "db", "log", "token_path"})


class LocalTrackerError(RuntimeError):
    """Local tracker configuration, ownership or readiness could not be established."""


@dataclass(frozen=True, slots=True)
class TrackerRecord:
    url: str
    pid: int
    store: str
    db: str
    log: str
    token_path: str

    def as_json(self) -> dict[str, str | int]:
        return asdict(self)


def _require_dir(directory: Path, *, require_private: bool = True) -> None:
    msg = f"tracker directory must be an {'owner-only' if require_private else 'owned'} directory, not a symlink"
    daemon.require_owned_directory(directory, error_type=LocalTrackerError, message=msg, require_private=require_private)


def _database_path(directory: Path, store: str) -> Path:
    return directory / f"index-{hashlib.sha256(store.encode('utf-8')).hexdigest()}.sqlite3"


def _common_flags(record: TrackerRecord) -> tuple[str, ...]:
    return ("--store", record.store, "--db", record.db, "--host", "127.0.0.1", "--port", str(urlsplit(record.url).port))


def read_tracker_record(directory: Path | None = None) -> TrackerRecord | None:
    """Read a private, well-formed loopback record; absent or stale JSON is not live."""
    root = (directory or DEFAULT_TRACKER_DIRECTORY).expanduser().absolute()
    if not root.exists() and not root.is_symlink():
        return None
    _require_dir(root)
    path = root / "record.json"
    if not path.exists() and not path.is_symlink():
        return None
    daemon.require_owner_only_record_file(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or set(value) != _RECORD_FIELDS:
            return None
        rec = TrackerRecord(**value)
        strs = (rec.url, rec.store, rec.db, rec.log, rec.token_path)
        if (
            isinstance(rec.pid, bool)
            or not isinstance(rec.pid, int)
            or rec.pid <= 0
            or not all(isinstance(s, str) for s in strs)
        ):
            return None
        p = urlsplit(rec.url)
        valid_url = p.scheme == "http" and p.hostname == "127.0.0.1" and bool(p.port and 1 <= p.port <= 65535)
        no_extra = not any((p.path, p.query, p.fragment, p.username is not None, p.password is not None))
        valid_paths = (
            rec.db in {str(root / "index.sqlite3"), str(_database_path(root, rec.store))}
            and rec.log == str(root / "tracker.log")
            and rec.token_path == str(root / "token")
        )
        return rec if (valid_url and no_extra and valid_paths) else None
    except (ValueError, TypeError):
        return None


def read_tracker_token(record: TrackerRecord) -> str:
    path = Path(record.token_path)
    _require_dir(path.parent)
    daemon.require_owner_only_record_file(path)
    token = path.read_text(encoding="utf-8").strip()
    if not token or len(token) > 4096 or any(ch.isspace() for ch in token):
        raise LocalTrackerError("tracker token file is invalid; restart with `eyvan track up --local`")
    return token


def tracker_health(url: str) -> bool:
    return daemon.probe_loopback_health(url, "/api/v1/tracking/health", service="eyvan-tracker", timeout_s=0.5)


def launch_tracker(argv: tuple[str, ...], environment: dict[str, str], log: Path) -> int:
    return daemon.spawn_detached(argv, log, env=environment).pid


def _is_native_binary(path: Path) -> bool:
    try:
        res = path.resolve(strict=True)
        if not stat.S_ISREG(res.stat().st_mode) or not os.access(res, os.X_OK):
            return False
        with res.open("rb") as h:
            return (magic := h.read(2)) != b"" and magic != b"#!"
    except OSError:
        return False


def discover_tracker_binary() -> Path | None:
    """Locate a compiled native ``eyvan-tracker`` binary across bundled, workspace, and PATH locations."""
    mod = Path(__file__).resolve()
    pkg, repo = mod.parents[2], mod.parents[3]
    subdirs = [f"rust/{p}target/{b}" for b in ("release", "debug") for p in ("", "crates/eyvan-tracker/")]
    cands = [pkg / "_bin/eyvan-tracker", *(repo / d / "eyvan-tracker" for d in subdirs)]
    cands += [Path(e) / "eyvan-tracker" for e in os.get_exec_path() if e]
    return next((c.resolve() for c in cands if _is_native_binary(c)), None)


@dataclass(kw_only=True)
class LocalTrackerSupervisor:
    """Serialize tracker startup and stop only a process with verified exact argv."""

    directory: Path | None = None
    launcher: tp.Callable[[tuple[str, ...], dict[str, str], Path], int] = launch_tracker
    health_probe: tp.Callable[[str], bool] = tracker_health
    process_liveness: tp.Callable[[int], bool] = daemon.process_is_alive
    argument_reader: tp.Callable[[int], tuple[str, ...] | None] = daemon._read_process_arguments
    process_terminator: tp.Callable[[int], None] | None = None
    process_killer: tp.Callable[[int], None] = daemon.force_kill_process
    clock: tp.Callable[[], float] = time.monotonic
    sleeper: tp.Callable[[float], None] = time.sleep
    binary_path: str | Path | None = None
    prefer_native: bool = True

    def __post_init__(self) -> None:
        self.directory = (self.directory or DEFAULT_TRACKER_DIRECTORY).expanduser().absolute()
        if self.process_terminator is None:
            self.process_terminator = lambda pid: os.kill(pid, signal.SIGTERM)
        self._binary_path = Path(self.binary_path).expanduser().resolve() if self.binary_path is not None else None

    def _write(self, path: Path, text: str) -> None:
        daemon.atomic_write_owner_only(
            path, text, error_type=LocalTrackerError, file_label="tracker file", temp_suffix=""
        )

    def _matches(self, record: TrackerRecord) -> bool:
        args, tail = self.argument_reader(record.pid), _common_flags(record)
        return bool(args) and (
            args[1:] == ("-m", "eyvan.track.tracker", *tail)
            or (Path(args[0]).name == "eyvan-tracker" and args[1:] == tail)
        )

    def status(self) -> dict[str, object]:
        if (rec := read_tracker_record(self.directory)) is None:
            return {"status": "stopped", "record": None}
        if not self.process_liveness(rec.pid):
            state = "stopped"
        elif not self._matches(rec):
            state = "unknown"
        else:
            state = "running" if self.health_probe(rec.url) else "unreachable"
        return {"status": state, "record": rec.as_json()}

    def up(self, *, store_uri: str | None = None, port: int = 8095, timeout_s: float = 15.0) -> TrackerRecord:
        assert isinstance(self.directory, Path)
        if not 1 <= port <= 65535:
            raise LocalTrackerError("tracker port must be between 1 and 65535")
        from eyvan.track._store import store_for_uri

        store = store_for_uri(store_uri or str(DEFAULT_TRACKING_STORE)).root
        if self.directory.exists() or self.directory.is_symlink():
            _require_dir(self.directory, require_private=False)
        daemon.prepare_owner_only_directory(self.directory)
        _require_dir(self.directory)
        with daemon.owner_only_startup_lock(self.directory / "startup.lock"):
            record = read_tracker_record(self.directory)
            if record is not None and self.process_liveness(record.pid):
                if not self._matches(record):
                    raise LocalTrackerError("recorded tracker process identity changed; refusing to replace it")
                if record.store != store or urlsplit(record.url).port != port:
                    raise LocalTrackerError("a tracker with different settings is running; run `eyvan track down` first")
                read_tracker_token(record)
                if self.health_probe(record.url):
                    return record
                raise LocalTrackerError("owned tracker health check failed; inspect its log or run `eyvan track down`")
            url = f"http://127.0.0.1:{port}"
            if self.health_probe(url):
                raise LocalTrackerError("tracker port already serves an unowned tracker; choose another --port")
            token_path, token = self.directory / "token", secrets.token_urlsafe(32)
            self._write(token_path, token + "\n")
            db, log = str(_database_path(self.directory, store)), str(self.directory / "tracker.log")
            draft = TrackerRecord(url, 1, store, db, log, str(token_path))
            binary = self._binary_path or (discover_tracker_binary() if self.prefer_native else None)
            flags = _common_flags(draft)
            argv = (str(binary), *flags) if binary is not None else (sys.executable, "-m", "eyvan.track.tracker", *flags)
            record = replace(draft, pid=self.launcher(argv, {**os.environ, "EYVAN_TRACKER_TOKEN": token}, Path(log)))
            try:
                self._write(self.directory / "record.json", json.dumps(record.as_json(), sort_keys=True) + "\n")
                deadline = self.clock() + timeout_s
                while self.process_liveness(record.pid):
                    if self.health_probe(url):
                        return record
                    if (remaining := deadline - self.clock()) <= 0:
                        break
                    self.sleeper(min(0.1, remaining))
                raise LocalTrackerError(f"tracker health check failed at {url}; inspect {record.log}")
            except BaseException:
                self._stop(record)
                raise

    def _stop(self, record: TrackerRecord) -> None:
        assert isinstance(self.directory, Path) and self.process_terminator is not None
        if self.process_liveness(record.pid):
            if not self._matches(record):
                raise LocalTrackerError("recorded tracker process identity changed; refusing to signal it")
            outcome = daemon.stop_verified_process(
                record.pid,
                process_liveness=self.process_liveness,
                process_verifier=lambda _pid: self._matches(record),
                process_terminator=self.process_terminator,
                process_killer=self.process_killer,
                graceful_timeout_s=5.0,
                forced_timeout_s=2.0,
                poll_interval_s=0.1,
                clock=self.clock,
                sleeper=self.sleeper,
            )
            if outcome != daemon.VerifiedProcessStopOutcome.STOPPED:
                raise LocalTrackerError(f"tracker stop could not be verified: {outcome}")
        for path in (self.directory / "record.json", Path(record.token_path)):
            if path.exists() or path.is_symlink():
                daemon.require_owner_only_record_file(path)
                path.unlink()

    def down(self) -> None:
        assert isinstance(self.directory, Path)
        if not self.directory.exists():
            return
        _require_dir(self.directory)
        with daemon.owner_only_startup_lock(self.directory / "startup.lock"):
            if (record := read_tracker_record(self.directory)) is not None:
                self._stop(record)


def _auto_resolve_tracker_store_uri() -> str | None:
    from eyvan import storage as _st

    try:
        if (config := _st.StorageConfigStore().load_if_exists()) is not None and config.monitoring is not None:
            return config.monitoring.uri
        ctx = _st.detect_gcp_context()
        if not ctx.project or not (ctx.on_gcp or _st.gcs_cli_available()):
            return None
        opts = {"create": True, "label_in_gcs": True, "configure_monitoring": True, "enable_auto_create": True}
        return _st.ensure_mother_buckets(project=ctx.project, persist=True, gcp_context=ctx, **opts).monitoring_uri
    except (_st.StorageError, ValueError, OSError):
        return None


def ensure_local_tracker(
    *, store_uri: str | None = None, port: int = 8095, timeout_s: float = 15.0, directory: Path | None = None
) -> tuple[TrackerRecord, bool]:
    supervisor = LocalTrackerSupervisor(directory=directory)
    if store_uri is None and supervisor.status().get("status") == "running":
        if (existing := read_tracker_record(supervisor.directory)) is not None:
            return existing, False
    resolved = store_uri if store_uri is not None or directory is not None else _auto_resolve_tracker_store_uri()
    return supervisor.up(store_uri=resolved, port=port, timeout_s=timeout_s), True
