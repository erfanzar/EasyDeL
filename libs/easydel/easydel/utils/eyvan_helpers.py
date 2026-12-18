# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Internal, stdlib-only runtime integration helpers between EasyDeL and Eyvan.

Top-level imports stay strictly within the Python standard library so importing
this module never loads ``eyvan``/``fastapi``/``uvicorn``, initializes JAX, or
spawns background threads.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import json
import math
import os
import signal
import sys
import tempfile
import threading
import time
import typing as tp
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

_RECLAIM_NOTICE_ENV = "EYVAN_RECLAIM_NOTICE_PATH"
_CHECKPOINT_RECEIPT_ENV = "EYVAN_CHECKPOINT_RECEIPT_PATH"
_WORKLOAD_ID_ENV = "EYVAN_WORKLOAD_ID"
_DEFAULT_RECLAIM_GRACE_SECONDS = 600
_VALID_RECLAIM_POLICIES = frozenset({"requeue", "stop"})

_PREEMPTION_LOCK = threading.Lock()
_SIGNAL_PREEMPTION_NOTICE: PreemptionNotice | None = None
_SIGNAL_CALLBACKS: list[tp.Callable[[PreemptionNotice], tp.Any]] = []
_SIGNAL_HANDLERS_INSTALLED: bool = False
_PREV_SIGNAL_HANDLERS: dict[int, tp.Any] = {}

_EYVAN_AUTO_TRACK_DEFAULT: bool = True
_EYVAN_AUTO_TRACK_VAR: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "easydel_eyvan_auto_track_enabled", default=None
)


@dataclasses.dataclass(slots=True)
class _EyvanAutoTrackToggle:
    """Handle returned by :func:`set_eyvan_auto_track_enabled` supporting direct and ``with`` usage."""

    _token: contextvars.Token[bool | None]
    enabled: bool
    _update_global: bool
    _prev_default: bool
    _reset: bool = False

    def reset(self) -> None:
        global _EYVAN_AUTO_TRACK_DEFAULT
        if not self._reset:
            self._reset = True
            if self._update_global:
                _EYVAN_AUTO_TRACK_DEFAULT = self._prev_default
            _EYVAN_AUTO_TRACK_VAR.reset(self._token)

    def __enter__(self) -> bool:
        return self.enabled

    def __exit__(self, *_exc: object) -> None:
        self.reset()


def is_eyvan_auto_track_enabled() -> bool:
    """Return whether implicit Eyvan auto-tracking (when ``use_eyvan_track=None``) is allowed."""
    override = _EYVAN_AUTO_TRACK_VAR.get()
    return _EYVAN_AUTO_TRACK_DEFAULT if override is None else bool(override)


def set_eyvan_auto_track_enabled(enabled: bool, *, global_default: bool = False) -> _EyvanAutoTrackToggle:
    """Enable or disable implicit Eyvan auto-tracking (imperatively or as a context manager)."""
    global _EYVAN_AUTO_TRACK_DEFAULT
    if not isinstance(enabled, bool):
        raise TypeError("set_eyvan_auto_track_enabled expects a boolean `enabled` argument.")
    prev = _EYVAN_AUTO_TRACK_DEFAULT
    if global_default:
        _EYVAN_AUTO_TRACK_DEFAULT = enabled
    return _EyvanAutoTrackToggle(_EYVAN_AUTO_TRACK_VAR.set(enabled), enabled, global_default, prev)


def _ensure_local_eyvan_store_writable(uri: str | None, *, project: str, org: str = "default") -> None:
    """Verify a local Eyvan tracking directory is creatable and writable; remote URIs no-op."""
    if uri is None:
        target = Path("~/.eyvan/tracking").expanduser() / org / project
    elif uri.startswith("file://"):
        target = Path(urllib.parse.unquote(urllib.parse.urlparse(uri).path)).expanduser()
    elif "://" in uri:
        return
    else:
        target = Path(uri).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    if not target.is_dir() or not os.access(target, os.W_OK | os.X_OK):
        raise PermissionError(f"Eyvan tracking store directory is not writable: {target}")


def _require_eyvan_storage() -> tp.Any:
    try:
        import eyvan.storage as eyvan_storage
    except ImportError as exc:
        raise ImportError("Eyvan storage helpers require `eyvan` (e.g. `uv sync` or `pip install eyvan`).") from exc
    return eyvan_storage


def get_storage(
    *,
    region: str | None = None,
    zone: str | None = None,
    project: str | None = None,
    bucket: str | None = None,
    create: bool | None = None,
    persist: bool = True,
    **kwargs: tp.Any,
) -> tp.Any:
    """Lazily delegate to :func:`eyvan.storage.get_storage`."""
    return _require_eyvan_storage().get_storage(
        region=region, zone=zone, project=project, bucket=bucket, create=create, persist=persist, **kwargs
    )


def storage_path(
    *parts: str,
    region: str | None = None,
    zone: str | None = None,
    project: str | None = None,
    bucket: str | None = None,
    create: bool | None = None,
    persist: bool = True,
    **kwargs: tp.Any,
) -> str:
    """Lazily delegate to :func:`eyvan.storage.storage_path`."""
    return _require_eyvan_storage().storage_path(
        *parts, region=region, zone=zone, project=project, bucket=bucket, create=create, persist=persist, **kwargs
    )


def get_monitoring_storage(
    *,
    project: str | None = None,
    location: str | None = None,
    region: str | None = None,
    zone: str | None = None,
    bucket: str | None = None,
    prefix: str | None = None,
    create: bool | None = None,
    persist: bool = True,
    **kwargs: tp.Any,
) -> tp.Any:
    """Lazily delegate to :func:`eyvan.storage.get_monitoring_storage`."""
    return _require_eyvan_storage().get_monitoring_storage(
        project=project,
        location=location,
        region=region,
        zone=zone,
        bucket=bucket,
        prefix=prefix,
        create=create,
        persist=persist,
        **kwargs,
    )


def monitoring_path(
    *parts: str,
    project: str | None = None,
    location: str | None = None,
    region: str | None = None,
    zone: str | None = None,
    bucket: str | None = None,
    prefix: str | None = None,
    create: bool | None = None,
    persist: bool = True,
    **kwargs: tp.Any,
) -> str:
    """Lazily delegate to :func:`eyvan.storage.monitoring_path`."""
    return _require_eyvan_storage().monitoring_path(
        *parts,
        project=project,
        location=location,
        region=region,
        zone=zone,
        bucket=bucket,
        prefix=prefix,
        create=create,
        persist=persist,
        **kwargs,
    )


def configure_storage(
    *,
    project: str | None = None,
    region: str | None = None,
    zone: str | None = None,
    bucket: str | None = None,
    monitoring_bucket: str | None = None,
    monitoring_location: str | None = None,
    monitoring_region: str | None = None,
    monitoring_prefix: str | None = None,
    auto_create: bool | None = None,
    create: bool = False,
    **kwargs: tp.Any,
) -> tp.Any:
    """Lazily delegate to :func:`eyvan.storage.configure_storage`."""
    return _require_eyvan_storage().configure_storage(
        project=project,
        region=region,
        zone=zone,
        bucket=bucket,
        monitoring_bucket=monitoring_bucket,
        monitoring_location=monitoring_location,
        monitoring_region=monitoring_region,
        monitoring_prefix=monitoring_prefix,
        auto_create=auto_create,
        create=create,
        **kwargs,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class PreemptionNotice:
    """Structured Eyvan graceful reclaim / preemption notice delivered inside a job."""

    reason: str = "reclaim"
    requested_by: str | None = None
    deadline_at: str | None = None
    deadline_epoch_s: float | None = None
    grace_seconds: int = _DEFAULT_RECLAIM_GRACE_SECONDS
    policy: str = "requeue"
    checkpoint_uri: str | None = None
    workload_id: str | None = None

    @property
    def remaining_seconds(self) -> float:
        """Return non-negative seconds remaining until the reclaim checkpoint deadline."""
        if self.deadline_epoch_s is not None:
            return max(0.0, float(self.deadline_epoch_s) - time.time())
        if self.deadline_at and (parsed := _parse_iso_timestamp(self.deadline_at)) is not None:
            return max(0.0, parsed - time.time())
        return float(max(int(self.grace_seconds), 0))


def _parse_iso_timestamp(value: str) -> float | None:
    if text := value.strip():
        with contextlib.suppress(ValueError):
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return float((dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt).timestamp())
    return None


def _opt_str(value: tp.Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _is_num(value: tp.Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_preemption_notice_payload(
    payload: tp.Mapping[str, tp.Any], *, environment: tp.Mapping[str, str] | None = None
) -> PreemptionNotice:
    """Construct a :class:`PreemptionNotice` from a decoded JSON mapping."""
    env = os.environ if environment is None else environment
    deadline_at, raw_epoch = _opt_str(payload.get("deadline_at")), payload.get("deadline_epoch_s")
    raw_grace, raw_policy = payload.get("grace_seconds"), _opt_str(payload.get("policy"))
    if _is_num(raw_epoch) and math.isfinite(float(raw_epoch)):
        epoch: float | None = float(raw_epoch)
    else:
        epoch = _parse_iso_timestamp(deadline_at) if deadline_at else None
    return PreemptionNotice(
        reason=_opt_str(payload.get("reason")) or "reclaim",
        requested_by=_opt_str(payload.get("requested_by")),
        deadline_at=deadline_at,
        deadline_epoch_s=epoch,
        grace_seconds=max(int(raw_grace), 0) if _is_num(raw_grace) else _DEFAULT_RECLAIM_GRACE_SECONDS,
        policy=raw_policy if raw_policy in _VALID_RECLAIM_POLICIES else "requeue",
        checkpoint_uri=_opt_str(payload.get("checkpoint_uri")),
        workload_id=_opt_str(payload.get("workload_id")) or _opt_str(env.get(_WORKLOAD_ID_ENV)),
    )


def _serialize_preemption_notice(notice: tp.Any) -> dict[str, tp.Any]:
    """Serialize any Eyvan or fallback preemption notice object into a JSON-safe dict."""
    keys = ("requested_by", "deadline_at", "checkpoint_uri", "workload_id")
    return {
        **{k: _opt_str(getattr(notice, k, None)) for k in keys},
        "reason": _opt_str(getattr(notice, "reason", None)) or "reclaim",
        "policy": _opt_str(getattr(notice, "policy", None)) or "requeue",
        "deadline_epoch_s": getattr(notice, "deadline_epoch_s", None),
        "grace_seconds": int(getattr(notice, "grace_seconds", _DEFAULT_RECLAIM_GRACE_SECONDS) or 0),
    }


def _read_json_dict(raw_path: str | None) -> dict[str, tp.Any] | None:
    if raw_path is not None:
        with contextlib.suppress(OSError, ValueError, TypeError):
            if isinstance(data := json.loads(Path(raw_path).read_text(encoding="utf-8")), dict):
                return data
    return None


def _read_notice_file(environment: tp.Mapping[str, str]) -> PreemptionNotice | None:
    data = _read_json_dict(_opt_str(environment.get(_RECLAIM_NOTICE_ENV)))
    return None if data is None else _parse_preemption_notice_payload(data, environment=environment)


def _get_eyvan_preemption_callable(name: str) -> tp.Callable[..., tp.Any] | None:
    """Lazily resolve a preemption callable from ``eyvan`` without importing ``eyvan.sdk``."""
    with contextlib.suppress(ImportError):
        import eyvan

        if callable(fn := getattr(eyvan, name, None)):
            return fn
        from eyvan.worker.runtime import preemption as eyvan_preemption

        if callable(fn := getattr(eyvan_preemption, name, None)):
            return fn
    return None


def _uninstall_eyvan_preemption_module(preemption_mod: tp.Any, *, on_main_thread: bool) -> None:
    """Safely uninstall or clear live notice state on ``eyvan.worker.runtime.preemption``."""
    if on_main_thread:
        if callable(uninstall := getattr(preemption_mod, "uninstall_preemption_handler", None)):
            uninstall()
        return

    install_lock = getattr(preemption_mod, "_install_lock", None)
    has_internal_state = (
        hasattr(preemption_mod, "_signal_notice")
        and hasattr(preemption_mod, "_installed_signals")
        and hasattr(preemption_mod, "_previous_handlers")
    )
    if (
        has_internal_state
        and install_lock is not None
        and hasattr(install_lock, "__enter__")
        and hasattr(install_lock, "__exit__")
    ):
        with install_lock:
            preemption_mod._signal_notice = None
            if isinstance(callbacks := getattr(preemption_mod, "_callbacks", None), list):
                callbacks.clear()
        return

    if callable(uninstall := getattr(preemption_mod, "uninstall_preemption_handler", None)):
        uninstall()


def uninstall_preemption_handler() -> None:
    """Restore previous ``SIGUSR1``/``SIGTERM`` handlers and clear live signal notice state."""
    global _SIGNAL_PREEMPTION_NOTICE, _SIGNAL_HANDLERS_INSTALLED
    on_main_thread = threading.current_thread() is threading.main_thread()
    with _PREEMPTION_LOCK:
        _SIGNAL_PREEMPTION_NOTICE = None
        _SIGNAL_CALLBACKS.clear()
        if on_main_thread:
            for signum, prev in list(_PREV_SIGNAL_HANDLERS.items()):
                with contextlib.suppress(OSError, ValueError):
                    signal.signal(signum, prev)
            _PREV_SIGNAL_HANDLERS.clear()
            _SIGNAL_HANDLERS_INSTALLED = False
    if (eyvan_fn := _get_eyvan_preemption_callable("uninstall_preemption_handler")) is not None:
        if not on_main_thread and getattr(eyvan_fn, "__module__", None) == "eyvan.worker.runtime.preemption":
            preemption_mod = sys.modules.get("eyvan.worker.runtime.preemption")
            if preemption_mod is not None and eyvan_fn is getattr(preemption_mod, "uninstall_preemption_handler", None):
                _uninstall_eyvan_preemption_module(preemption_mod, on_main_thread=False)
                return
        eyvan_fn()


def _reset_fallback_preemption_state() -> None:
    on_main_thread = threading.current_thread() is threading.main_thread()
    with contextlib.suppress(Exception):
        uninstall_preemption_handler()
    if (preemption_mod := sys.modules.get("eyvan.worker.runtime.preemption")) is not None:
        with contextlib.suppress(Exception):
            _uninstall_eyvan_preemption_module(preemption_mod, on_main_thread=on_main_thread)


def preemption_notice(environment: tp.Mapping[str, str] | None = None) -> tp.Any:
    """Return the active Eyvan graceful reclaim / preemption notice, or ``None``."""
    if (fn := _get_eyvan_preemption_callable("preemption_notice")) is not None:
        return fn() if environment is None else fn(environment=environment)
    file_notice = _read_notice_file(os.environ if environment is None else environment)
    return file_notice if file_notice is not None else (_SIGNAL_PREEMPTION_NOTICE if environment is None else None)


def reclaim_requested(environment: tp.Mapping[str, str] | None = None) -> bool:
    """Return ``True`` when an Eyvan reclaim / preemption notice is active."""
    if (fn := _get_eyvan_preemption_callable("reclaim_requested")) is not None:
        return bool(fn() if environment is None else fn(environment=environment))
    return preemption_notice(environment=environment) is not None


def _fallback_signal_handler(signum: int, frame: tp.Any) -> None:
    global _SIGNAL_PREEMPTION_NOTICE
    if (notice := _read_notice_file(os.environ)) is None:
        sig_name = str(signum)
        with contextlib.suppress(ValueError):
            sig_name = signal.Signals(signum).name
        deadline = time.time() + float(_DEFAULT_RECLAIM_GRACE_SECONDS)
        notice = PreemptionNotice(
            reason=f"signal:{sig_name}",
            deadline_at=datetime.fromtimestamp(deadline, tz=UTC).isoformat(),
            deadline_epoch_s=deadline,
            workload_id=_opt_str(os.environ.get(_WORKLOAD_ID_ENV)),
        )
    _SIGNAL_PREEMPTION_NOTICE = notice
    for cb in tuple(_SIGNAL_CALLBACKS):
        with contextlib.suppress(Exception):
            cb(notice)
    if callable(prev := _PREV_SIGNAL_HANDLERS.get(signum)) and prev is not _fallback_signal_handler:
        with contextlib.suppress(Exception):
            prev(signum, frame)


def install_preemption_handler(callback: tp.Callable[[tp.Any], tp.Any] | None = None) -> None:
    """Install an idempotent ``SIGUSR1``/``SIGTERM`` graceful preemption signal handler."""
    if (fn := _get_eyvan_preemption_callable("install_preemption_handler")) is not None:
        fn() if callback is None else fn(callback=callback)
        return
    global _SIGNAL_HANDLERS_INSTALLED
    with _PREEMPTION_LOCK:
        if callback is not None and callback not in _SIGNAL_CALLBACKS:
            _SIGNAL_CALLBACKS.append(callback)
        if _SIGNAL_HANDLERS_INSTALLED or threading.current_thread() is not threading.main_thread():
            return
        for sig_name in ("SIGUSR1", "SIGTERM"):
            if (sig := getattr(signal, sig_name, None)) is not None:
                with contextlib.suppress(OSError, ValueError):
                    if (prev := signal.getsignal(sig)) is not _fallback_signal_handler:
                        _PREV_SIGNAL_HANDLERS[int(sig)] = prev
                        signal.signal(sig, _fallback_signal_handler)
        _SIGNAL_HANDLERS_INSTALLED = True


def _write_receipt_0600(target: Path, payload: dict[str, tp.Any]) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".eyvan-ckpt-receipt-", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with contextlib.suppress(AttributeError, OSError):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write((json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        with contextlib.suppress(OSError):
            os.chmod(target, 0o600)
        return target
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def acknowledge_checkpoint(
    uri: str, *, step: int | None = None, environment: tp.Mapping[str, str] | None = None
) -> Path | None:
    """Acknowledge a saved reclaim checkpoint so Eyvan can hand it to the resumed attempt."""
    if (fn := _get_eyvan_preemption_callable("acknowledge_checkpoint")) is not None:
        return fn(uri, step=step) if environment is None else fn(uri, step=step, environment=environment)
    env = os.environ if environment is None else environment
    receipt_raw = _opt_str(env.get(_CHECKPOINT_RECEIPT_ENV))
    step_val = int(step) if step is not None else None
    payload = {"checkpoint_uri": str(uri), "step": step_val, "recorded_at": datetime.now(UTC).isoformat()}
    written = _write_receipt_0600(Path(receipt_raw), payload) if receipt_raw else None
    if env.get("EYVAN_PROGRESS_URL") and env.get("EYVAN_MANAGED_RESULT_TOKEN"):
        with contextlib.suppress(Exception):
            from eyvan.worker.runtime.progress import report_progress

            report_progress(
                step=max(step_val, 0) if step_val is not None else None,
                message=f"Reclaim checkpoint saved: {uri}",
                environment=env,
            )
    return written


def resume_checkpoint_uri(environment: tp.Mapping[str, str] | None = None) -> str | None:
    """Return the Eyvan resume checkpoint URI for a rescheduled attempt, or ``None``."""
    if (fn := _get_eyvan_preemption_callable("resume_checkpoint_uri")) is not None:
        return fn() if environment is None else fn(environment=environment)
    env = os.environ if environment is None else environment
    if direct := _opt_str(env.get("EYVAN_RESUME_CHECKPOINT_URI")):
        return direct
    data = _read_json_dict(_opt_str(env.get(_CHECKPOINT_RECEIPT_ENV)))
    return None if data is None else _opt_str(data.get("checkpoint_uri"))


__all__ = (
    "PreemptionNotice",
    "acknowledge_checkpoint",
    "configure_storage",
    "get_monitoring_storage",
    "get_storage",
    "install_preemption_handler",
    "is_eyvan_auto_track_enabled",
    "monitoring_path",
    "preemption_notice",
    "reclaim_requested",
    "resume_checkpoint_uri",
    "set_eyvan_auto_track_enabled",
    "storage_path",
    "uninstall_preemption_handler",
)
