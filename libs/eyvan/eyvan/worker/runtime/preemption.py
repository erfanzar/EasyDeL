# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stdlib-only in-job graceful preemption and reclaim notice protocol."""

from __future__ import annotations

import json
import math
import os
import signal
import tempfile
import threading
import time
import typing as tp
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType

RECLAIM_NOTICE_PATH_ENV = "EYVAN_RECLAIM_NOTICE_PATH"
CHECKPOINT_RECEIPT_PATH_ENV = "EYVAN_CHECKPOINT_RECEIPT_PATH"
RESUME_CHECKPOINT_URI_ENV = "EYVAN_RESUME_CHECKPOINT_URI"
_VALID_POLICIES = frozenset(("requeue", "stop"))

_signal_notice: PreemptionNotice | None = None
_callbacks: list[tp.Callable[[PreemptionNotice], tp.Any]] = []
_installed_signals: set[int] = set()
_previous_handlers: dict[int, tp.Any] = {}
_install_lock = threading.Lock()


def _parse_iso_epoch(raw: str | None) -> float | None:
    if not raw or not isinstance(raw, str) or not (s := raw.strip()):
        return None
    try:
        parsed = datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
    except ValueError:
        return None
    return (parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed).timestamp()


def _optional_str(value: object) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _optional_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def _non_negative_int(value: object, *, default: int = 0) -> int:
    if not isinstance(value, bool):
        if isinstance(value, (int, float)) and math.isfinite(value):
            return max(int(value), 0)
        if isinstance(value, str):
            try:
                return max(int(value.strip()), 0)
            except ValueError:
                pass
    return default


def _atomic_write_json_0600(path: Path, payload: tp.Mapping[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


@dataclass(frozen=True, slots=True)
class PreemptionNotice:
    """Structured notice delivered to a running workload on graceful reclaim."""

    reason: str
    requested_by: str | None = None
    deadline_at: str | None = None
    deadline_epoch_s: float | None = None
    grace_seconds: int = 0
    policy: str = "requeue"
    checkpoint_uri: str | None = None
    workload_id: str | None = None

    @property
    def remaining_seconds(self) -> float:
        if self.deadline_epoch_s is not None and math.isfinite(self.deadline_epoch_s):
            return max(0.0, self.deadline_epoch_s - time.time())
        if (parsed := _parse_iso_epoch(self.deadline_at)) is not None:
            return max(0.0, parsed - time.time())
        return float(max(self.grace_seconds, 0))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: tp.Mapping[str, object]) -> PreemptionNotice | None:
        if (raw_reason := _optional_str(data.get("reason"))) is None:
            return None
        raw_policy = _optional_str(data.get("policy")) or "requeue"
        deadline_at = _optional_str(data.get("deadline_at"))
        deadline_epoch = _optional_float(data.get("deadline_epoch_s"))
        if deadline_epoch is None and deadline_at is not None:
            deadline_epoch = _parse_iso_epoch(deadline_at)
        return cls(
            raw_reason,
            _optional_str(data.get("requested_by")),
            deadline_at,
            deadline_epoch,
            _non_negative_int(data.get("grace_seconds")),
            raw_policy if raw_policy in _VALID_POLICIES else "requeue",
            _optional_str(data.get("checkpoint_uri")),
            _optional_str(data.get("workload_id")),
        )


def write_reclaim_notice(path: str | os.PathLike[str], notice: PreemptionNotice | tp.Mapping[str, object]) -> Path:
    """Atomically write a reclaim notice JSON file with ``0600`` permissions."""
    return _atomic_write_json_0600(
        Path(path), notice.to_dict() if isinstance(notice, PreemptionNotice) else dict(notice)
    )


def _read_notice_file(environ: tp.Mapping[str, str]) -> PreemptionNotice | None:
    if not (raw_path := environ.get(RECLAIM_NOTICE_PATH_ENV, "").strip()):
        return None
    try:
        doc = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(doc, dict) or (notice := PreemptionNotice.from_dict(doc)) is None:
        return None
    if notice.workload_id is None and (wid := _optional_str(environ.get("EYVAN_WORKLOAD_ID"))) is not None:
        return replace(notice, workload_id=wid)
    return notice


def read_checkpoint_receipt(path: str | os.PathLike[str]) -> dict[str, tp.Any] | None:
    """Read and validate one checkpoint receipt file, or return ``None`` if absent/invalid."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return doc if isinstance(doc, dict) and _optional_str(doc.get("checkpoint_uri")) is not None else None


def preemption_notice(environment: tp.Mapping[str, str] | None = None) -> PreemptionNotice | None:
    """Return the active reclaim/preemption notice from file or signal state."""
    return _read_notice_file(os.environ if environment is None else environment) or _signal_notice


def reclaim_requested(environment: tp.Mapping[str, str] | None = None) -> bool:
    """Fast O(1) check for whether a graceful reclaim or preemption has been requested."""
    if _signal_notice is not None:
        return True
    env = os.environ if environment is None else environment
    return bool(env.get(RECLAIM_NOTICE_PATH_ENV, "").strip()) and _read_notice_file(env) is not None


def _handle_preemption_signal(signum: int, frame: FrameType | None) -> None:
    global _signal_notice
    try:
        sig_name = signal.Signals(signum).name
    except ValueError:
        sig_name = f"signal {signum}"
    notice = (
        _read_notice_file(os.environ)
        or _signal_notice
        or PreemptionNotice(
            reason=f"received {sig_name}",
            checkpoint_uri=_optional_str(os.environ.get("EYVAN_CHECKPOINT_URI")),
            workload_id=_optional_str(os.environ.get("EYVAN_WORKLOAD_ID")),
        )
    )
    _signal_notice = notice
    for cb in tuple(_callbacks):
        try:
            cb(notice)
        except Exception:
            pass
    if callable(prev := _previous_handlers.get(signum)) and prev is not _handle_preemption_signal:
        prev(signum, frame)


def install_preemption_handler(callback: tp.Callable[[PreemptionNotice], tp.Any] | None = None) -> None:
    """Install an idempotent, chaining ``SIGUSR1``/``SIGTERM`` preemption handler."""
    with _install_lock:
        if callback is not None and callback not in _callbacks:
            _callbacks.append(callback)
        if threading.current_thread() is not threading.main_thread():
            return
        targets = [signal.SIGTERM, *([sig] if isinstance(sig := getattr(signal, "SIGUSR1", None), int) else [])]
        for signum in targets:
            if signum in _installed_signals:
                continue
            try:
                prev = signal.getsignal(signum)
                signal.signal(signum, _handle_preemption_signal)
            except (OSError, ValueError):
                continue
            _previous_handlers[signum] = prev
            _installed_signals.add(signum)


def uninstall_preemption_handler() -> None:
    """Restore previous signal handlers and clear live signal state."""
    global _signal_notice
    with _install_lock:
        if threading.current_thread() is threading.main_thread():
            for signum in tuple(_installed_signals):
                try:
                    signal.signal(signum, _previous_handlers.get(signum, signal.SIG_DFL))
                except (OSError, ValueError):
                    pass
            _installed_signals.clear()
            _previous_handlers.clear()
        _callbacks.clear()
        _signal_notice = None


def acknowledge_checkpoint(
    uri: str, *, step: int | None = None, environment: tp.Mapping[str, str] | None = None
) -> Path | None:
    """Persist a durable checkpoint URI receipt and optionally report progress."""
    if not (cleaned := uri.strip() if isinstance(uri, str) else ""):
        raise ValueError("checkpoint uri must be a non-empty string")
    if step is not None and (isinstance(step, bool) or not isinstance(step, int) or step < 0):
        raise ValueError("checkpoint step must be a non-negative integer")
    env = os.environ if environment is None else environment
    raw_rp = env.get(CHECKPOINT_RECEIPT_PATH_ENV, "").strip()
    written = (
        _atomic_write_json_0600(
            Path(raw_rp), {"checkpoint_uri": cleaned, "step": step, "recorded_at": datetime.now(UTC).isoformat()}
        )
        if raw_rp
        else None
    )
    if env.get("EYVAN_PROGRESS_URL") and env.get("EYVAN_MANAGED_RESULT_TOKEN"):
        try:
            from eyvan.worker.runtime.progress import report_progress

            report_progress(step=step, message=f"checkpoint saved: {cleaned}", environment=env)
        except Exception:
            pass
    return written


def resume_checkpoint_uri(environment: tp.Mapping[str, str] | None = None) -> str | None:
    """Return the checkpoint URI this attempt should resume from, if any."""
    env = os.environ if environment is None else environment
    if direct := env.get(RESUME_CHECKPOINT_URI_ENV, "").strip():
        return direct
    if not (raw_rp := env.get(CHECKPOINT_RECEIPT_PATH_ENV, "").strip()):
        return None
    receipt = read_checkpoint_receipt(raw_rp)
    return None if receipt is None else _optional_str(receipt.get("checkpoint_uri"))


__all__ = (
    "CHECKPOINT_RECEIPT_PATH_ENV",
    "RECLAIM_NOTICE_PATH_ENV",
    "RESUME_CHECKPOINT_URI_ENV",
    "PreemptionNotice",
    "acknowledge_checkpoint",
    "install_preemption_handler",
    "preemption_notice",
    "read_checkpoint_receipt",
    "reclaim_requested",
    "resume_checkpoint_uri",
    "uninstall_preemption_handler",
    "write_reclaim_notice",
)
