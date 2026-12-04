# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Framework-agnostic unified :class:`EyvanTracker` for training, RL, and evaluation loops.

Standard library only — safe to import inside any Python, PyTorch, JAX, or custom
RL job without pulling heavy ML dependencies. Transparently accepts Python
primitives/lists, NumPy arrays, PyTorch tensors, and JAX arrays via duck-typing
or a caller-supplied ``read_array`` adapter.

Example::

    import eyvan.track as track

    with track.EyvanTracker(project="my-rl", name="grpo-run", owner="alice") as tracker:
        tracker.log_metrics({"train/loss": 0.42, "tokens_per_step": 4096}, step=1)
        tracker.log_rl_batch(
            step=1,
            prompts=["2+2=?"],
            completions=["4", "5"],
            rewards=[1.0, 0.0],
            advantages=[1.0, -1.0],
            completion_mask=[[1], [1]],
            generation_factor=2,
        )
        tracker.log_agentic_episodes(
            [
                track.TrackedEpisode(
                    reward=1.0,
                    turns=(track.TrackedTurn(reward=1.0, action_text="solve", action_tokens=12, terminated=True),),
                    action_tokens=12,
                    prompt_text="Fix bug",
                    response_text="Fixed.",
                )
            ],
            step=1,
            env_name="code-sandbox",
        )
"""

from __future__ import annotations

import collections.abc
import hashlib
import logging
import math
import os
import re
import threading
import time
import typing as tp
import warnings
import weakref
from dataclasses import dataclass

from eyvan.track import _format as fmt
from eyvan.track import _rich, _run, _store

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Wire-contract limits (derived directly from _format / _rich / _run)
# ---------------------------------------------------------------------------

VALID_VISIBILITIES: frozenset[str] = frozenset(_run.VALID_VISIBILITIES)

MAX_ROLLOUTS_PER_STEP = 8
MAX_COMPLETION_GROUPS_PER_STEP = 8
MAX_GROUP_SIZE = _rich.MAX_GROUP_SIZE
MAX_ROLLOUT_STEPS = _rich.MAX_ROLLOUT_STEPS
MAX_TEXT_LEN = _rich.MAX_TEXT
MAX_OBS_PREVIEW_CHARS = 400
TABLE_MAX_ROWS = _rich.MAX_ROWS
TABLE_MAX_COLUMNS = _rich.MAX_COLUMNS
MAX_HIST_BINS = fmt.MAX_HIST_BINS
MAX_ACTION_NAMES = _rich.MAX_ACTION_NAMES
MAX_ACTION_NAME_LEN = 64
MAX_TRACKS = _rich.MAX_TRACKS
MAX_LABEL_LEN = _rich.MAX_LABEL
MAX_NAME_LEN = _run._MAX_NAME
MAX_TAGS = _run._MAX_TAGS
MAX_TAG_LEN = 64
MAX_KEY_LEN = 128
MAX_EXTRA = 32
MAX_ACTOR_LEN = 64
MAX_ENV_LEN = 128
MAX_CHECKPOINT_LEN = 256
MAX_INT64 = (1 << 63) - 1
MIN_INT64 = -(1 << 63)
HISTOGRAM_MAX_SAMPLES = 4096

EPISODE_KINDS: frozenset[str] = frozenset(fmt.EPISODE_KINDS)
FINISH_STATUSES: frozenset[str] = frozenset(fmt.FINISH_STATUSES)

_TRACKING_URI_ENV = fmt.TRACKING_URI_ENV
_WORKLOAD_ID_ENV = "EYVAN_WORKLOAD_ID"

_KEY_RE = re.compile(r"[A-Za-z0-9_./-]{1,128}")
_KEY_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_./-]+")
_SLUG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SLUG_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")

_INIT_LOCK = threading.Lock()
_GCP_CONTEXT_LOCK = threading.Lock()
_GCP_CONTEXT_CACHE: dict[int, tp.Any] = {}

ReadArrayFn: tp.TypeAlias = tp.Callable[[tp.Any], tuple[bool, tp.Any]]


# ---------------------------------------------------------------------------
# Normalized structured records for multi-turn / agentic RL tracking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackedTurn:
    """Normalized per-turn telemetry for multi-turn or agentic RL rollouts.

    Attributes:
        reward: Scalar reward received on this turn.
        action_text: Text label describing the action or assistant generation.
        action_tokens: Number of action tokens generated in this turn.
        obs_tokens: Optional number of observation/tool tokens returned on this turn.
        terminated: Whether the environment terminated cleanly on this turn.
        truncated: Whether the turn was truncated by a token or step limit.
        mean_logprob: Optional mean behavior-policy log-probability for this turn.
    """

    reward: float = 0.0
    action_text: str = ""
    action_tokens: int = 0
    obs_tokens: int | None = None
    terminated: bool = False
    truncated: bool = False
    mean_logprob: float | None = None


@dataclass(frozen=True)
class TrackedEpisode:
    """Normalized multi-turn or agentic RL episode for :meth:`EyvanTracker.log_agentic_episodes`.

    Any multi-turn trainer or custom RL loop converts its native trajectory
    objects into a sequence of :class:`TrackedEpisode` records and passes them
    to :meth:`EyvanTracker.log_agentic_episodes`.

    Attributes:
        reward: Total episode return.
        turns: Ordered per-turn records used to emit sampled Eyvan rollouts.
        num_steps: Explicit episode turn/step count (defaults to ``len(turns)``).
        action_tokens: Total action tokens generated across the episode.
        truncated: Whether the episode was truncated.
        success: Explicit success indicator (defaults to ``isfinite(reward) and reward > 0``).
        env: Optional per-episode environment name override.
        group_key: Identifier grouping episodes that share a prompt/seed into
            one Eyvan completion group (e.g. ``"p0"`` or ``"g0"``).
        episode_id: Optional explicit rollout episode ID (defaults to ``s{step}-e{idx}``).
        prompt_text: Prompt text shared by episodes in the completion group.
        response_text: Formatted multi-turn response transcript for completions view.
        extra: Optional mapping of numeric episode extras (up to 32 finite fields).
        reward_components: Optional mapping of ``{component_name: weighted_value}``
            when reporting decomposed rewards on completion cards.
    """

    reward: float
    turns: tuple[TrackedTurn, ...] = ()
    num_steps: int | None = None
    action_tokens: int = 0
    truncated: bool = False
    success: bool | None = None
    env: str | None = None
    group_key: str | int = 0
    episode_id: str | None = None
    prompt_text: str = ""
    response_text: str = ""
    extra: tp.Mapping[str, tp.Any] | None = None
    reward_components: tp.Mapping[str, float] | None = None


# ---------------------------------------------------------------------------
# Framework-agnostic array/scalar coercion and sanitization helpers
# ---------------------------------------------------------------------------


def is_complex_dtype(dtype: tp.Any) -> bool:
    """Return True when ``dtype`` looks like a complex numeric dtype."""
    if dtype is None:
        return False
    return "complex" in str(dtype).lower()


def is_bfloat16_dtype(dtype: tp.Any) -> bool:
    """Return True when ``dtype`` looks like ``bfloat16``."""
    if dtype is None:
        return False
    return "bfloat16" in str(dtype).lower()


def is_real_dtype(dtype: tp.Any) -> bool:
    """Return True for real numeric or boolean dtypes, rejecting complex/string/object dtypes."""
    if dtype is None:
        return True
    name = str(dtype).lower()
    if "complex" in name:
        return False
    if is_bfloat16_dtype(dtype) or "float" in name or "int" in name or "bool" in name:
        return True
    kind = getattr(dtype, "kind", None)
    return kind in {"b", "i", "u", "f"}


def _is_array_like(value: tp.Any) -> bool:
    """Return True for array/tensor/scalar-array objects (NumPy, PyTorch, JAX, etc.)."""
    if isinstance(value, bool | int | float | complex | str | bytes | bytearray | list | tuple | dict | set):
        return False
    return callable(getattr(value, "tolist", None)) or callable(getattr(value, "item", None))


def default_read_array(value: tp.Any) -> tuple[bool, tp.Any]:
    """Read an arbitrary Python/NumPy/PyTorch/JAX value safely without requiring ML packages.

    Returns:
        ``(ok, host_value)`` where ``ok`` is ``False`` for complex dtypes or
        unreadable/sharded device tensors.
    """
    if isinstance(value, complex):
        return False, None
    if isinstance(value, bool | int | float | str | bytes | bytearray | list | tuple | dict | set) or value is None:
        return True, value
    # Guard against non-addressable sharded arrays (e.g. multi-host JAX arrays) when no custom reader is set.
    if getattr(value, "is_fully_addressable", True) is False:
        if not getattr(value, "is_fully_replicated", False):
            return False, None
        sharding = getattr(value, "sharding", None)
        if sharding is not None and not getattr(sharding, "has_addressable_devices", True):
            return False, None
    dtype = getattr(value, "dtype", None)
    if dtype is not None and is_complex_dtype(dtype):
        return False, None
    # PyTorch tensor support (duck-typed without importing torch).
    detach = getattr(value, "detach", None)
    if callable(detach):
        try:
            value = detach()
        except Exception:
            pass
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        try:
            value = cpu()
        except Exception:
            pass
    # Cast bfloat16 tensors/arrays to float32 before conversion so Python float() / tolist() always succeeds.
    if is_bfloat16_dtype(getattr(value, "dtype", None)):
        astype = getattr(value, "astype", None)
        if callable(astype):
            try:
                value = astype("float32")
            except Exception:
                pass
        else:
            to_float = getattr(value, "float", None)
            if callable(to_float):
                try:
                    value = to_float()
                except Exception:
                    pass
    return True, value


def _extract_host_value(value: tp.Any, read_array: ReadArrayFn | None = None) -> tuple[bool, tp.Any]:
    reader = default_read_array if read_array is None else read_array
    ok, raw = reader(value)
    if not ok:
        return False, None
    if isinstance(raw, complex):
        return False, None
    dtype = getattr(raw, "dtype", None)
    if dtype is not None and is_complex_dtype(dtype):
        return False, None
    return True, raw


def _unwrap_singleton(value: tp.Any) -> tuple[bool, tp.Any]:
    """If ``value`` is a 0-d or size-1 array/scalar, return ``(True, python_scalar)``."""
    ndim = getattr(value, "ndim", None)
    size = getattr(value, "size", None)
    if callable(size):
        # PyTorch Tensor.size() -> shape; use numel() for total element count.
        numel = getattr(value, "numel", None)
        size = numel() if callable(numel) else None
    if ndim is not None and size is not None:
        if ndim != 0 and size != 1:
            return False, None
        dtype = getattr(value, "dtype", None)
        if dtype is not None and not is_real_dtype(dtype):
            return False, None
        if is_bfloat16_dtype(dtype):
            try:
                return True, float(value)
            except Exception:
                pass
        reshape = getattr(value, "reshape", None)
        if callable(reshape):
            try:
                value = reshape(())
            except Exception:
                pass
        item_fn = getattr(value, "item", None)
        if callable(item_fn):
            try:
                return True, item_fn()
            except Exception:
                return False, None
        return False, None
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        dtype = getattr(value, "dtype", None)
        if dtype is not None and not is_real_dtype(dtype):
            return False, None
        if is_bfloat16_dtype(dtype):
            try:
                return True, float(value)
            except Exception:
                pass
        try:
            return True, item_fn()
        except Exception:
            return False, None
    return False, None


def is_real_number(value: tp.Any) -> bool:
    """Return True for real numeric scalars, explicitly excluding booleans and complex numbers."""
    if isinstance(value, bool | complex):
        return False
    if isinstance(value, int | float):
        return True
    if _is_array_like(value) and getattr(value, "ndim", 0) == 0:
        dtype = getattr(value, "dtype", None)
        if dtype is not None and ("bool" in str(dtype).lower() or is_complex_dtype(dtype)):
            return False
        ok, scalar = _unwrap_singleton(value)
        return ok and isinstance(scalar, int | float) and not isinstance(scalar, bool)
    return False


def is_real_int(value: tp.Any) -> bool:
    """Return True for integer scalars, explicitly excluding booleans."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if _is_array_like(value) and getattr(value, "ndim", 0) == 0:
        dtype = getattr(value, "dtype", None)
        if dtype is not None and ("bool" in str(dtype).lower() or is_complex_dtype(dtype)):
            return False
        ok, scalar = _unwrap_singleton(value)
        return ok and isinstance(scalar, int) and not isinstance(scalar, bool)
    return False


def to_scalar(value: tp.Any, *, read_array: ReadArrayFn | None = None) -> tuple[bool, float]:
    """Extract a Python float from a scalar or 0-d/size-1 array, returning ``(ok, float_value)``."""
    if value is None or isinstance(value, str | bytes | bytearray | complex):
        return False, 0.0
    if isinstance(value, bool):
        return True, 1.0 if value else 0.0
    if isinstance(value, int | float):
        return True, float(value)
    ok_read, host_val = _extract_host_value(value, read_array=read_array)
    if not ok_read or host_val is None:
        return False, 0.0
    if isinstance(host_val, bool):
        return True, 1.0 if host_val else 0.0
    if isinstance(host_val, int | float):
        return True, float(host_val)
    ok_item, item = _unwrap_singleton(host_val)
    if not ok_item:
        return False, 0.0
    if isinstance(item, bool):
        return True, 1.0 if item else 0.0
    if isinstance(item, int | float):
        return True, float(item)
    return False, 0.0


def coerce_int(
    value: tp.Any,
    *,
    minimum: int | None = None,
    maximum: int = MAX_INT64,
    clamp_min: bool = False,
    allow_float_round: bool = False,
    read_array: ReadArrayFn | None = None,
) -> int | None:
    """Coerce a Python/NumPy/PyTorch/JAX scalar into a bounded int, rejecting bools and complex values."""
    if value is None or isinstance(value, bool | str | bytes | bytearray | complex):
        return None
    ok_read, host_val = _extract_host_value(value, read_array=read_array)
    if not ok_read or host_val is None:
        return None
    if _is_array_like(host_val):
        dtype = getattr(host_val, "dtype", None)
        if dtype is not None and ("bool" in str(dtype).lower() or not is_real_dtype(dtype)):
            return None
        ok_item, host_val = _unwrap_singleton(host_val)
        if not ok_item:
            return None

    if isinstance(host_val, bool):
        return None
    if isinstance(host_val, int):
        result = int(host_val)
    elif isinstance(host_val, float):
        if not math.isfinite(host_val):
            return None
        if allow_float_round:
            result = round(host_val)
        elif host_val.is_integer():
            result = int(host_val)
        else:
            return None
    else:
        return None

    if minimum is not None and result < minimum:
        if clamp_min:
            result = minimum
        else:
            return None
    if result > maximum:
        result = maximum
    return result


def _flatten_nested(seq: tp.Any, out: list[tp.Any]) -> None:
    if isinstance(seq, list | tuple):
        for item in seq:
            _flatten_nested(item, out)
    else:
        out.append(seq)


def coerce_sequence(value: tp.Any, *, read_array: ReadArrayFn | None = None) -> list[tp.Any] | None:
    """Coerce a 1-D or N-D array/sequence (excluding strings/mappings/complex arrays) into a flat list."""
    if value is None or isinstance(value, str | bytes | bytearray | tp.Mapping | complex):
        return None
    ok_read, host_val = _extract_host_value(value, read_array=read_array)
    if not ok_read or host_val is None:
        return None
    tolist = getattr(host_val, "tolist", None)
    if callable(tolist):
        dtype = getattr(host_val, "dtype", None)
        if dtype is not None and is_complex_dtype(dtype):
            return None
        if is_bfloat16_dtype(dtype):
            astype = getattr(host_val, "astype", None)
            if callable(astype):
                try:
                    host_val = astype("float32")
                except Exception:
                    pass
        raw_list = host_val.tolist()
        if not isinstance(raw_list, list):
            return [raw_list]
        flat: list[tp.Any] = []
        _flatten_nested(raw_list, flat)
        return flat
    if isinstance(host_val, list | tuple):
        return list(host_val)
    if isinstance(host_val, collections.abc.Iterable):
        return list(host_val)
    return None


def coerce_float_matrix(
    value: tp.Any,
    *,
    read_array: ReadArrayFn | None = None,
) -> tuple[list[list[float]], tuple[int, ...]] | None:
    """Convert a 1-D or 2-D numeric array/sequence into ``(rows_2d, original_shape)`` of floats."""
    if value is None or isinstance(value, str | bytes | bytearray | tp.Mapping | complex):
        return None
    ok_read, host_val = _extract_host_value(value, read_array=read_array)
    if not ok_read or host_val is None:
        return None
    dtype = getattr(host_val, "dtype", None)
    if dtype is not None and not is_real_dtype(dtype):
        return None
    tolist = getattr(host_val, "tolist", None)
    raw = tolist() if callable(tolist) else host_val
    if isinstance(raw, tuple):
        raw = list(raw)
    if not isinstance(raw, list):
        ok, fval = to_scalar(raw, read_array=read_array)
        if not ok:
            return None
        return [[fval]], ()
    if not raw:
        return [], (0,)
    first = raw[0]
    if isinstance(first, list | tuple):
        rows: list[list[float]] = []
        col_len: int | None = None
        for row in raw:
            if not isinstance(row, list | tuple):
                return None
            if col_len is None:
                col_len = len(row)
            elif len(row) != col_len:
                return None
            f_row: list[float] = []
            for elem in row:
                ok, fval = to_scalar(elem, read_array=read_array)
                if not ok:
                    return None
                f_row.append(fval)
            rows.append(f_row)
        return rows, (len(rows), col_len or 0)
    vec: list[float] = []
    for elem in raw:
        ok, fval = to_scalar(elem, read_array=read_array)
        if not ok:
            return None
        vec.append(fval)
    return [vec], (len(vec),)


def flatten_floats(value: tp.Any, *, read_array: ReadArrayFn | None = None) -> list[float] | None:
    """Convert any real numeric array/sequence into a flat list of Python floats, or ``None`` if invalid."""
    if value is None or isinstance(value, str | bytes | bytearray | tp.Mapping | complex):
        return None
    ok_read, host_val = _extract_host_value(value, read_array=read_array)
    if not ok_read or host_val is None:
        return None
    dtype = getattr(host_val, "dtype", None)
    if dtype is not None and not is_real_dtype(dtype):
        return None
    seq = coerce_sequence(host_val, read_array=None)
    if seq is None:
        ok, fval = to_scalar(host_val, read_array=None)
        return [fval] if ok else None
    out: list[float] = []
    for item in seq:
        ok, fval = to_scalar(item, read_array=None)
        if not ok:
            return None
        out.append(fval)
    return out


def normalize_meta_value(value: tp.Any, *, read_array: ReadArrayFn | None = None) -> tp.Any:
    """Convert array/tensor/scalar values into host-native JSON-friendly values for config/summary records."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, complex):
        return None
    ok_read, host_val = _extract_host_value(value, read_array=read_array)
    if not ok_read:
        return None
    if _is_array_like(host_val):
        ndim = getattr(host_val, "ndim", None)
        size = getattr(host_val, "size", None)
        if callable(size):
            numel = getattr(host_val, "numel", None)
            size = numel() if callable(numel) else None
        if ndim == 0 or size == 1:
            ok_item, item = _unwrap_singleton(host_val)
            return item if ok_item else None
        tolist = getattr(host_val, "tolist", None)
        if callable(tolist):
            return tolist()
    return host_val


def normalize_visibility(
    value: tp.Any,
    *,
    field_name: str = "visibility",
) -> tp.Literal["private", "shared", "team"] | None:
    """Validate and normalize an Eyvan run visibility string (``private``, ``shared``, or ``team``)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"`{field_name}` must be a string when provided, got {type(value).__name__}: {value!r}")
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    if cleaned not in VALID_VISIBILITIES:
        raise ValueError(f"`{field_name}` must be one of ('private', 'shared', 'team'), got {value!r}")
    return tp.cast(tp.Literal["private", "shared", "team"], cleaned)


def sanitize_slug(value: tp.Any, fallback: str = "eyvan") -> str:
    """Sanitize a project or scope identifier to Eyvan's ``[A-Za-z0-9][A-Za-z0-9._-]{0,127}`` slug."""
    if value is None:
        return fallback
    slug = _SLUG_UNSAFE_RE.sub("-", str(value).strip()).strip("-._")
    slug = slug[:MAX_KEY_LEN]
    if not slug or slug in {".", ".."} or not _SLUG_RE.fullmatch(slug):
        return fallback
    return slug


def sanitize_key(key: tp.Any) -> str:
    """Sanitize a metric/histogram/config key to Eyvan's ``[A-Za-z0-9_./-]{1,128}`` regex."""
    raw = str(key).strip()
    if _KEY_RE.fullmatch(raw):
        return raw
    sanitized = _KEY_UNSAFE_RE.sub("_", raw)
    sanitized = re.sub(r"/{2,}", "/", sanitized).strip("_")
    if not sanitized:
        return "metric"
    if len(sanitized) > MAX_KEY_LEN:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        sanitized = f"{sanitized[: MAX_KEY_LEN - 9]}_{digest}"
    if not _KEY_RE.fullmatch(sanitized):
        return "metric"
    return sanitized


def sanitize_tags(
    tags: tp.Iterable[tp.Any] | None,
    *,
    default_tags: tp.Iterable[str] = (),
) -> tuple[str, ...]:
    """Merge default tags with caller tags, deduplicating within Eyvan's 64-tag / 64-char limits."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in (*default_tags, *(tags or ())):
        if raw is None:
            continue
        tag = str(raw).strip()[:MAX_TAG_LEN].strip()
        if not tag or tag in seen:
            continue
        seen.add(tag)
        cleaned.append(tag)
        if len(cleaned) >= MAX_TAGS:
            break
    return tuple(cleaned)


def sanitize_utf8_text(value: tp.Any, limit: int) -> str:
    """Coerce text to strict UTF-8 (replacing lone surrogates) and clip to ``limit`` characters."""
    return str(value).encode("utf-8", errors="replace").decode("utf-8")[:limit]


def clip_text(text: tp.Any, limit: int = MAX_TEXT_LEN) -> str:
    """Return a UTF-8-safe string bounded to ``limit`` characters with ellipsis on truncation."""
    s = "" if text is None else str(text)
    s = s.encode("utf-8", errors="replace").decode("utf-8")
    if len(s) > limit:
        return s[: max(0, limit - 3)] + "..." if limit >= 3 else s[:limit]
    return s


def sanitize_text_label(value: tp.Any, limit: int) -> str | None:
    """Coerce an optional short label into a non-empty bounded UTF-8 string."""
    if value is None or isinstance(value, bool):
        return None
    dtype = getattr(value, "dtype", None)
    if dtype is not None and "bool" in str(dtype).lower():
        return None
    text = sanitize_utf8_text(str(value).strip(), limit)
    if not text:
        return None
    return text


def sanitize_axes(
    axes: tp.Mapping[str, tp.Any] | None,
    *,
    read_array: ReadArrayFn | None = None,
) -> dict[str, float] | None:
    """Sanitize extra Eyvan x-axes to ``{valid_key: finite_float}`` or ``None`` when empty."""
    if not isinstance(axes, tp.Mapping):
        return None
    cleaned: dict[str, float] = {}
    for key, raw in axes.items():
        if raw is None:
            continue
        ok, val = to_scalar(raw, read_array=read_array)
        if ok and math.isfinite(val):
            cleaned[sanitize_key(key)] = float(val)
    return cleaned or None


def sanitize_extra(
    extra: tp.Mapping[str, tp.Any] | None,
    *,
    read_array: ReadArrayFn | None = None,
) -> dict[str, float] | None:
    """Sanitize episode ``extra`` fields to at most 32 valid finite numeric keys."""
    if not isinstance(extra, tp.Mapping):
        return None
    cleaned: dict[str, float] = {}
    for key, raw in extra.items():
        if raw is None:
            continue
        ok_val, fval = to_scalar(raw, read_array=read_array)
        if not (ok_val and math.isfinite(fval)):
            continue
        skey = sanitize_key(key)
        if skey not in cleaned and len(cleaned) >= MAX_EXTRA:
            continue
        cleaned[skey] = float(fval)
    return cleaned or None


def normalize_rollout_actions(
    raw_actions: list[tp.Any],
    raw_action_names: list[tp.Any] | None,
    *,
    read_array: ReadArrayFn | None = None,
) -> tuple[list[int | None], list[str] | None]:
    """Normalize rollout actions to integer indices plus optional bounded ``action_names``."""
    sanitized_names: list[str] | None = None
    if raw_action_names is not None:
        sanitized_names = [
            (sanitize_utf8_text(str(name).strip(), MAX_ACTION_NAME_LEN) or "action")
            for name in raw_action_names[:MAX_ACTION_NAMES]
        ]

    int_actions: list[int | None] = []
    all_int_like = True
    for item in raw_actions:
        if item is None:
            int_actions.append(None)
            continue
        coerced = coerce_int(item, minimum=MIN_INT64, maximum=MAX_INT64, read_array=read_array)
        if coerced is None:
            all_int_like = False
            break
        int_actions.append(coerced)
    if all_int_like:
        return int_actions, sanitized_names

    palette: list[str] = list(sanitized_names) if sanitized_names is not None else []
    name_to_idx: dict[str, int] = {name: idx for idx, name in enumerate(palette)}
    indexed_actions: list[int | None] = []
    for item in raw_actions:
        if item is None:
            indexed_actions.append(None)
            continue
        label = sanitize_utf8_text(str(item).strip(), MAX_ACTION_NAME_LEN) or "action"
        idx = name_to_idx.get(label)
        if idx is None:
            if len(palette) < MAX_ACTION_NAMES - 1:
                idx = len(palette)
                palette.append(label)
                name_to_idx[label] = idx
            else:
                other_idx = name_to_idx.get("other")
                if other_idx is None:
                    if len(palette) < MAX_ACTION_NAMES:
                        other_idx = len(palette)
                        palette.append("other")
                    else:
                        other_idx = MAX_ACTION_NAMES - 1
                        palette[other_idx] = "other"
                    name_to_idx["other"] = other_idx
                idx = other_idx
        indexed_actions.append(idx)
    return indexed_actions, palette or None


def histogram_tuple_to_samples(
    bin_counts: tp.Any,
    bin_edges: tp.Any,
    *,
    max_samples: int = HISTOGRAM_MAX_SAMPLES,
    read_array: ReadArrayFn | None = None,
) -> list[float]:
    """Convert pre-binned ``(bin_counts, bin_edges)`` to a bounded list of float samples."""
    counts_raw = flatten_floats(bin_counts, read_array=read_array)
    edges_raw = flatten_floats(bin_edges, read_array=read_array)
    if not counts_raw or not edges_raw:
        return []
    n_bins = min(len(counts_raw), max(len(edges_raw) - 1, 0))
    if n_bins == 0:
        return []

    counts: list[int] = [max(round(c), 0) if math.isfinite(c) else 0 for c in counts_raw[:n_bins]]
    total = sum(counts)
    if total <= 0:
        return []

    if total > max_samples:
        scale = max_samples / float(total)
        nonzero_indices = [i for i, c in enumerate(counts) if c > 0]
        preserve_nonzero = len(nonzero_indices) <= max_samples
        scaled = [round(c * scale) for c in counts]
        if preserve_nonzero:
            for i in nonzero_indices:
                if scaled[i] == 0:
                    scaled[i] = 1
        excess = sum(scaled) - max_samples
        if excess > 0:
            floor_per_bin = 1 if preserve_nonzero else 0
            for idx in sorted(range(n_bins), key=lambda i: scaled[i], reverse=True):
                if excess <= 0:
                    break
                min_keep = floor_per_bin if counts[idx] > 0 else 0
                reducible = scaled[idx] - min_keep
                if reducible > 0:
                    take = min(reducible, excess)
                    scaled[idx] -= take
                    excess -= take
        if sum(scaled) == 0 and nonzero_indices:
            stride = max(1, len(nonzero_indices) // max_samples)
            for idx in nonzero_indices[::stride][:max_samples]:
                scaled[idx] = 1
        counts = scaled

    samples: list[float] = []
    for i in range(n_bins):
        cnt = counts[i]
        if cnt > 0:
            center = 0.5 * (edges_raw[i] + edges_raw[i + 1])
            samples.extend([center] * cnt)
    return samples


def close_run(run: tp.Any, *, status: str = "finished") -> None:
    """Best-effort flush, finish, and thread join for an Eyvan tracking run handle."""
    if run is None:
        return
    resolved_status = status if status in FINISH_STATUSES else "finished"
    try:
        if not getattr(run, "finished", False):
            run.finish(status=resolved_status)
    except Exception:
        pass
    thread = getattr(run, "_thread", None)
    if isinstance(thread, threading.Thread) and thread.is_alive() and thread is not threading.current_thread():
        try:
            thread.join(timeout=1.0)
        except Exception:
            pass


def in_workload_env() -> bool:
    """Return True when running inside an Eyvan workload with tracking env configured."""
    return bool(os.environ.get(_TRACKING_URI_ENV, "").strip() or os.environ.get(_WORKLOAD_ID_ENV, "").strip())


def clear_auto_caches() -> None:
    """Clear process-level Eyvan auto-detection caches (used by tests)."""
    with _GCP_CONTEXT_LOCK:
        _GCP_CONTEXT_CACHE.clear()


def _import_eyvan_storage():
    try:
        import eyvan.storage as eyvan_storage
    except ImportError:
        return None
    return eyvan_storage


def detect_gcp_context(*, storage_loader: tp.Callable[[], tp.Any] | None = None) -> tp.Any:
    """Safely fetch and cache ``eyvan.storage.detect_gcp_context()`` without raising."""
    storage = _import_eyvan_storage() if storage_loader is None else storage_loader()
    if storage is None:
        return None
    detect_fn = getattr(storage, "detect_gcp_context", None)
    if not callable(detect_fn):
        return None
    cache_key = id(detect_fn)
    with _GCP_CONTEXT_LOCK:
        if cache_key in _GCP_CONTEXT_CACHE:
            return _GCP_CONTEXT_CACHE[cache_key]
    try:
        ctx = detect_fn()
    except Exception:
        ctx = None
    with _GCP_CONTEXT_LOCK:
        _GCP_CONTEXT_CACHE[cache_key] = ctx
    return ctx


def resolve_default_tracking_uri(
    *,
    explicit_uri: str | None,
    project: str,
    org: str = "default",
    storage_loader: tp.Callable[[], tp.Any] | None = None,
) -> str | None:
    """Resolve the Eyvan tracking scope URI with bare-root normalization and bucket discovery.

    Resolution order:
    1. Explicit ``explicit_uri`` if non-empty (bare tracking store roots such as
       ``gs://bucket/easydel/eyvan-tracking`` or configured monitoring/local store
       roots are automatically scoped to ``.../<org>/<project>``).
    2. Pre-existing ``EYVAN_TRACKING_URI`` environment variable if set (preserving
       control-plane pre-scoped URIs while scoping bare store roots).
    3. ``eyvan.storage.resolve_default_tracking_uri(project=project, org=org, allow_create=False)``.
    4. ``None`` so ``eyvan.track.start()`` falls back to ``~/.eyvan/tracking/default/<project>``.
    """
    if isinstance(explicit_uri, str) and explicit_uri.strip():
        storage = _import_eyvan_storage() if storage_loader is None else storage_loader()
        known_roots = _store.collect_known_store_roots(
            default_local_store=_run.DEFAULT_LOCAL_STORE,
            storage=storage,
        )
        return _store.scope_tracking_uri(
            explicit_uri,
            project=project,
            org=org,
            known_store_roots=known_roots,
        )
    env_uri = os.environ.get(_TRACKING_URI_ENV, "").strip()
    if env_uri:
        storage = _import_eyvan_storage() if storage_loader is None else storage_loader()
        known_roots = _store.collect_known_store_roots(
            default_local_store=_run.DEFAULT_LOCAL_STORE,
            storage=storage,
        )
        return _store.scope_tracking_uri(
            env_uri,
            project=project,
            org=org,
            known_store_roots=known_roots,
        )
    storage = _import_eyvan_storage() if storage_loader is None else storage_loader()
    if storage is None:
        return None
    resolver = getattr(storage, "resolve_default_tracking_uri", None)
    if not callable(resolver):
        return None
    try:
        resolved = resolver(project=project, org=org, allow_create=False)
    except Exception:
        return None
    if isinstance(resolved, str) and resolved.strip():
        return resolved.strip()
    return None


# ---------------------------------------------------------------------------
# Pure-Python RL telemetry math (works with lists, NumPy, PyTorch, JAX)
# ---------------------------------------------------------------------------


def compute_icepop_active_ratios(
    is_ratio: tp.Any,
    active_mask: tp.Any,
    *,
    read_array: ReadArrayFn | None = None,
) -> tuple[list[float], float, float, float]:
    """Compute IcePop / importance-sampling ratio stats over active action tokens (``active_mask > 0``)."""
    mask_mat = coerce_float_matrix(active_mask, read_array=read_array)
    ratio_mat = coerce_float_matrix(is_ratio, read_array=read_array)
    if mask_mat is None or ratio_mat is None:
        return [], 0.0, 0.0, 0.0
    mask_rows, mask_shape = mask_mat
    ratio_rows, ratio_shape = ratio_mat

    active: list[float] = []
    if len(mask_shape) == 2:
        n_rows, n_cols = mask_shape
        if len(ratio_shape) == 1 and ratio_shape[0] == n_rows:
            r_vec = ratio_rows[0]
            for i in range(n_rows):
                val = r_vec[i]
                for j in range(n_cols):
                    if mask_rows[i][j] > 0.0:
                        active.append(val)
        elif ratio_shape == mask_shape:
            for i in range(n_rows):
                for j in range(n_cols):
                    if mask_rows[i][j] > 0.0:
                        active.append(ratio_rows[i][j])
        elif len(ratio_shape) == 2 and ratio_shape[0] == n_rows and ratio_shape[1] == 1:
            for i in range(n_rows):
                val = ratio_rows[i][0]
                for j in range(n_cols):
                    if mask_rows[i][j] > 0.0:
                        active.append(val)
        elif len(ratio_shape) == 0:
            val = ratio_rows[0][0]
            for i in range(n_rows):
                for j in range(n_cols):
                    if mask_rows[i][j] > 0.0:
                        active.append(val)
        else:
            return [], 0.0, 0.0, 0.0
    elif len(mask_shape) == 1 and ratio_shape == mask_shape:
        for m, r in zip(mask_rows[0], ratio_rows[0], strict=True):
            if m > 0.0:
                active.append(r)
    else:
        return [], 0.0, 0.0, 0.0

    if not active:
        return [], 0.0, 0.0, 0.0
    finite = [v for v in active if math.isfinite(v)]
    ratio_mean = sum(finite) / len(finite) if finite else 0.0
    ratio_max = max(finite) if finite else 0.0
    masked_frac = sum(1 for v in active if v == 0.0) / len(active)
    return active, ratio_mean, ratio_max, masked_frac


def compute_per_episode_kl(
    policy_logps: tp.Any,
    ref_logps: tp.Any,
    active_mask: tp.Any,
    kl_estimator: str = "k3",
    *,
    read_array: ReadArrayFn | None = None,
) -> list[float | None]:
    """Compute per-episode mean KL over active action tokens in float64 precision."""
    pol_mat = coerce_float_matrix(policy_logps, read_array=read_array)
    ref_mat = coerce_float_matrix(ref_logps, read_array=read_array)
    mask_mat = coerce_float_matrix(active_mask, read_array=read_array)
    if pol_mat is None or ref_mat is None or mask_mat is None:
        return []
    pol_rows, pol_shape = pol_mat
    ref_rows, ref_shape = ref_mat
    mask_rows, mask_shape = mask_mat
    if not (pol_shape == ref_shape == mask_shape):
        return []

    est = str(kl_estimator or "k3").lower()
    out: list[float | None] = []
    for p_row, r_row, m_row in zip(pol_rows, ref_rows, mask_rows, strict=True):
        vals: list[float] = []
        for p, r, m in zip(p_row, r_row, m_row, strict=True):
            if m <= 0.0:
                continue
            diff = r - p
            if est == "k1":
                tok_kl = -diff
            elif est == "k2":
                tok_kl = 0.5 * diff * diff
            elif est == "l2":
                tok_kl = diff * diff
            else:
                clamped = max(-80.0, min(80.0, diff))
                tok_kl = math.exp(clamped) - clamped - 1.0
            if math.isfinite(tok_kl):
                vals.append(tok_kl)
        out.append(sum(vals) / len(vals) if vals else None)
    return out


def select_rollout_sample_indices(
    rewards: tp.Sequence[float],
    eligible_indices: tp.Sequence[int],
    cap: int = MAX_ROLLOUTS_PER_STEP,
) -> list[int]:
    """Select up to ``cap`` episode indices prioritizing best reward, worst reward, then remaining."""
    if not eligible_indices or cap <= 0:
        return []
    selected: list[int] = []
    finite = [idx for idx in eligible_indices if math.isfinite(float(rewards[idx]))]
    if finite:
        best_idx = max(finite, key=lambda idx: (float(rewards[idx]), -idx))
        worst_idx = min(finite, key=lambda idx: (float(rewards[idx]), idx))
        selected.append(best_idx)
        if worst_idx != best_idx and len(selected) < cap:
            selected.append(worst_idx)
    seen = set(selected)
    for idx in eligible_indices:
        if len(selected) >= cap:
            break
        if idx not in seen:
            selected.append(idx)
            seen.add(idx)
    return selected


def encode_action_labels(raw_texts: tp.Sequence[str]) -> tuple[list[int], list[str]]:
    """Map per-turn action strings into Eyvan int action IDs and bounded ``action_names``."""
    action_names: list[str] = []
    name_to_idx: dict[str, int] = {}
    action_ids: list[int] = []
    for turn_i, raw in enumerate(raw_texts):
        cleaned = (
            " ".join(str(raw or "").split())
            .encode("utf-8", errors="replace")
            .decode("utf-8")[:MAX_ACTION_NAME_LEN]
            .strip()
        )
        if not cleaned:
            cleaned = f"turn_{turn_i}"
        existing = name_to_idx.get(cleaned)
        if existing is not None:
            action_ids.append(existing)
        elif len(action_names) < MAX_ACTION_NAMES:
            idx = len(action_names)
            action_names.append(cleaned)
            name_to_idx[cleaned] = idx
            action_ids.append(idx)
        else:
            action_ids.append(MAX_ACTION_NAMES - 1)
    return action_ids, action_names


def resolve_unique_reward_names(
    raw_names: tp.Sequence[str],
    num_cols: int,
    *,
    has_environment_feedback: bool = False,
) -> list[str]:
    """Deduplicate and pad reward-function names to match ``num_cols`` columns."""
    names_in = list(raw_names)
    if has_environment_feedback:
        names_in.append("environment")
    reward_names: list[str] = []
    seen_names: set[str] = set()
    for col_idx in range(num_cols):
        base_name = names_in[col_idx] if col_idx < len(names_in) else f"reward_{col_idx}"
        name = base_name
        if name in seen_names:
            name = f"{base_name}_{col_idx}"
        seen_names.add(name)
        reward_names.append(name)
    return reward_names


def align_weighted_reward_components(
    group_totals: tp.Any,
    rewards_pf_slice: tp.Any,
    reward_names: tp.Sequence[str],
    weights: tp.Any,
    *,
    read_array: ReadArrayFn | None = None,
) -> tp.Any:
    """Return weighted per-component rewards dict when components sum to ``group_totals``, else ``group_totals``."""
    if not reward_names or rewards_pf_slice is None or weights is None:
        return group_totals
    totals_list = flatten_floats(group_totals, read_array=read_array)
    pf_mat = coerce_float_matrix(rewards_pf_slice, read_array=read_array)
    weights_list = flatten_floats(weights, read_array=read_array)
    if totals_list is None or pf_mat is None or weights_list is None:
        return group_totals
    pf_rows, pf_shape = pf_mat
    num_cols = len(reward_names)
    if len(pf_shape) != 2 or pf_shape[0] != len(totals_list) or pf_shape[1] < num_cols or len(weights_list) < num_cols:
        return group_totals

    sanitized_cols: list[list[float]] = [[] for _ in range(num_cols)]
    for row_idx, total_val in enumerate(totals_list):
        total_finite = math.isfinite(total_val)
        row_sum = 0.0
        for col_idx in range(num_cols):
            weighted = pf_rows[row_idx][col_idx] * weights_list[col_idx]
            if not total_finite:
                cell = math.nan
            elif math.isnan(weighted):
                cell = 0.0
            else:
                cell = weighted
            sanitized_cols[col_idx].append(cell)
            if total_finite:
                row_sum += cell
        if total_finite:
            if not math.isfinite(row_sum) or not math.isclose(row_sum, total_val, rel_tol=1e-4, abs_tol=1e-5):
                return group_totals
        else:
            if math.isfinite(row_sum):
                return group_totals
    return {name: sanitized_cols[col_idx] for col_idx, name in enumerate(reward_names)}


# ---------------------------------------------------------------------------
# Unified framework-agnostic EyvanTracker
# ---------------------------------------------------------------------------


class EyvanTracker:
    """Unified, framework-agnostic Eyvan tracker for training, RL, and evaluation loops.

    Owns the lazy :class:`~eyvan.track.Run` lifecycle, monotonic x-axis accumulators
    (``wall_s``, ``tokens``, ``env_turns``, ``action_tokens``), checkpoint/eval
    summary bookkeeping, and every Eyvan dashboard primitive:

    * Scalars, histograms, summaries, configs, and tables (:meth:`log_metrics`,
      :meth:`log_histogram`, :meth:`log_distributions`, :meth:`log_table`,
      :meth:`log_summary`, :meth:`log_checkpoint`, :meth:`log_eval_summary`,
      :meth:`log_final_summary`).
    * RL episodes, trajectories, and grouped completions (:meth:`log_episode`,
      :meth:`log_episodes`, :meth:`log_rollout`, :meth:`log_completions`).
    * High-level single-turn and multi-turn/agentic RL batch entry points
      (:meth:`log_rl_batch`, :meth:`log_agentic_episodes`).

    Can be used directly from any Python/PyTorch/JAX training script (including
    as a ``with EyvanTracker(...) as tracker:`` context manager) or subclassed by
    framework adapters such as EasyDeL's ``TrainingArguments`` tracker.
    """

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        uri: str | None = None,
        project: str | None = None,
        name: str | None = None,
        group: str | None = None,
        owner: str | None = None,
        visibility: str | None = None,
        experiment: str | None = None,
        tags: tp.Iterable[str] | None = None,
        default_tags: tp.Iterable[str] = (),
        config: tp.Mapping[str, tp.Any] | None = None,
        flush_interval_s: float = 5.0,
        ranks: str = "zero",
        episode_ranks: str | None = None,
        environment: tp.Mapping[str, str] | None = None,
        report_progress: bool = True,
        max_steps: int | None = None,
        run: tp.Any | None = None,
        read_array: ReadArrayFn | None = None,
    ) -> None:
        self._enabled_override = enabled
        self._uri = uri
        self._project = project
        self._name = name
        self._group = group
        self._owner = owner
        self._visibility = normalize_visibility(visibility, field_name="visibility")
        self._experiment = experiment
        self._tags = tuple(tags) if tags is not None else ()
        self._default_tags = tuple(default_tags)
        self._config = dict(config) if isinstance(config, tp.Mapping) else None
        self._flush_interval_s = float(flush_interval_s)
        self._ranks = str(ranks or "zero")
        self._episode_ranks = episode_ranks
        self._environment = dict(environment) if isinstance(environment, tp.Mapping) else None
        self._report_progress = bool(report_progress)
        self._max_steps = max_steps
        self._read_array_fn: ReadArrayFn = default_read_array if read_array is None else read_array

        self._run: tp.Any | None = run
        self._owns_run: bool = run is None
        self._init_failed: bool = False
        self._finalizer: weakref.finalize | None = None

        self.wall_start_t: float | None = None
        self.tokens_seen: float = 0.0
        self.total_turns: int = 0
        self.total_action_tokens: int = 0
        self.checkpoints_saved: int = 0
        self.last_eval_summary_metrics: dict[str, float] | None = None

    def __enter__(self) -> EyvanTracker:
        self.ensure_run()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: tp.Any) -> None:
        del tb
        status = "finished" if exc_type is None else ("aborted" if issubclass(exc_type, KeyboardInterrupt) else "failed")
        self.log_final_summary(stop_reason=exc_type.__name__ if exc_type is not None else None)
        self.close(status=status)

    # ---- extension hooks for framework adapters --------------------------

    def _read_array(self, value: tp.Any) -> tuple[bool, tp.Any]:
        return self._read_array_fn(value)

    @property
    def enabled(self) -> bool:
        """Whether Eyvan experiment tracking is active for this tracker."""
        if self._init_failed:
            return False
        if self._enabled_override is False:
            return False
        if self._enabled_override is True:
            return True
        if self._run is not None:
            return True
        if isinstance(self._uri, str) and self._uri.strip():
            return True
        if in_workload_env():
            return True
        return True

    @property
    def run(self) -> tp.Any:
        """Return the cached Eyvan ``Run`` handle without triggering lazy startup."""
        return self._run

    @run.setter
    def run(self, value: tp.Any) -> None:
        self._run = value

    @property
    def active_run(self) -> tp.Any:
        """Return an already-initialized, non-finished Eyvan run without triggering lazy startup."""
        run = self.run
        if run is not None and not getattr(run, "finished", False):
            return run
        return None

    def _get_eyvan_track_module(self) -> tp.Any:
        import eyvan.track as eyvan_track

        return eyvan_track

    def _get_progress_reporter(self) -> tp.Callable[..., tp.Any] | None:
        try:
            from eyvan.worker.runtime.progress import report_progress

            return report_progress
        except Exception:
            return None

    def _should_report_progress(self, log_as: str | None) -> bool:
        return log_as is None and self._report_progress

    def _is_rank_zero_for_progress(self) -> bool:
        env = self._environment if self._environment is not None else os.environ
        for key in ("EYVAN_DISTRIBUTED_PROCESS_ID", "JAX_PROCESS_ID", "RANK"):
            raw = (env.get(key) or "").strip()
            if raw:
                try:
                    return int(raw) == 0
                except ValueError:
                    pass
        return True

    def _resolve_progress_total_steps(self) -> int | None:
        return self._max_steps

    def _resolve_kl_estimator(self, kl_estimator: str | None) -> str:
        return str(kl_estimator or "k3")

    def _check_init_failed(self) -> bool:
        return self._init_failed

    def _mark_init_failed(self) -> None:
        self._init_failed = True

    def _register_finalizer(self, run: tp.Any) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()
        self._finalizer = weakref.finalize(self, close_run, run)

    def _detach_finalizer(self) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None

    def _prepare_start_kwargs(
        self,
        *,
        trainer: tp.Any = None,
        model: tp.Any = None,
        env_name: str | None = None,
    ) -> tuple[dict[str, tp.Any], bool, int]:
        """Build kwargs for ``eyvan.track.start(...)``, returning ``(kwargs, will_write, rank_num)``."""
        del trainer, model, env_name
        project = sanitize_slug(self._project or "eyvan", fallback="eyvan")
        run_name = (
            sanitize_utf8_text(self._name.strip(), MAX_NAME_LEN).strip() or None
            if isinstance(self._name, str) and self._name.strip()
            else None
        )
        group = (
            sanitize_utf8_text(self._group.strip(), MAX_NAME_LEN).strip() or None
            if isinstance(self._group, str) and self._group.strip()
            else None
        )
        tags = sanitize_tags(self._tags, default_tags=self._default_tags)
        uri = resolve_default_tracking_uri(
            explicit_uri=self._uri if isinstance(self._uri, str) else None,
            project=project,
            org="default",
        )
        flush_interval_s = self._flush_interval_s
        if not math.isfinite(flush_interval_s) or flush_interval_s <= 0:
            flush_interval_s = 5.0
        ranks = self._ranks
        ep_ranks = self._episode_ranks or ranks

        start_kwargs: dict[str, tp.Any] = {
            "name": run_name,
            "project": project,
            "group": group,
            "tags": tags,
            "config": self._config,
            "uri": uri,
            "ranks": ranks,
            "episode_ranks": ep_ranks,
            "flush_interval_s": flush_interval_s,
            "environment": self._environment,
        }
        if isinstance(self._owner, str) and self._owner.strip():
            clean_owner = sanitize_utf8_text(self._owner.strip(), MAX_NAME_LEN).strip()
            if clean_owner:
                start_kwargs["owner"] = clean_owner
        if self._visibility is not None:
            start_kwargs["visibility"] = self._visibility
        if isinstance(self._experiment, str) and self._experiment.strip():
            clean_experiment = sanitize_utf8_text(self._experiment.strip(), MAX_NAME_LEN).strip()
            if clean_experiment:
                start_kwargs["experiment"] = clean_experiment

        rank_num = 0 if self._is_rank_zero_for_progress() else 1
        will_write = ranks == "all" or rank_num == 0
        return start_kwargs, will_write, rank_num

    def _preflight_store_writable(self, uri: str | None, *, project: str, org: str = "default") -> None:
        """Optional local store writability preflight hook (overridden by adapters if needed)."""
        del uri, project, org

    # ---- run lifecycle ---------------------------------------------------

    def ensure_run(
        self,
        *,
        trainer: tp.Any = None,
        model: tp.Any = None,
        env_name: str | None = None,
    ) -> tp.Any:
        """Lazily initialize and return the cached Eyvan :class:`~eyvan.track.Run`."""
        if not self.enabled or self._check_init_failed():
            return None
        cached = self.active_run
        if cached is not None:
            return cached

        with _INIT_LOCK:
            if self._check_init_failed():
                return None
            cached = self.run
            if cached is not None:
                if not getattr(cached, "finished", False):
                    return cached
                self.run = None

            eyvan_track = self._get_eyvan_track_module()
            if eyvan_track is None:
                return None

            try:
                start_kwargs, will_write, rank_num = self._prepare_start_kwargs(
                    trainer=trainer,
                    model=model,
                    env_name=env_name,
                )
                if will_write:
                    self._preflight_store_writable(
                        start_kwargs.get("uri"),
                        project=str(start_kwargs.get("project") or "eyvan"),
                        org="default",
                    )
                run = eyvan_track.start(**start_kwargs)
            except Exception as exc:
                self._mark_init_failed()
                warnings.warn(
                    f"Failed to initialize Eyvan tracking ({type(exc).__name__}: {exc}); "
                    "disabling Eyvan tracking for this run.",
                    UserWarning,
                    stacklevel=2,
                )
                return None

            self.run = run
            self._owns_run = True
            self._register_finalizer(run)
            if rank_num == 0 and getattr(run, "active", True):
                run_id = getattr(run, "id", None)
                store_root = getattr(run, "store_root", None)
                resolved_name = getattr(run, "name", start_kwargs.get("name"))
                self._log_active_banner(resolved_name, run_id, store_root)
            return run

    def _log_active_banner(self, name: tp.Any, run_id: tp.Any, store_root: tp.Any) -> None:
        """Emit the one-time startup banner when tracking activates on rank 0."""
        logger.info(
            "Eyvan tracking active: name=%s run_id=%s store=%s (view with `eyvan dashboard`)",
            name,
            run_id,
            store_root,
        )

    def close(self, status: str = "finished") -> None:
        """Idempotently flush, finish, and clear the cached Eyvan tracking run."""
        with _INIT_LOCK:
            self._detach_finalizer()
            run = self.run
            self.run = None
        if self._owns_run:
            close_run(run, status=status)
        elif run is not None:
            try:
                run.flush()
            except Exception:
                pass

    # ---- axes, scalars, histograms, tables, summaries, checkpoints -------

    def build_axes(
        self,
        metrics: tp.Mapping[str, tp.Any] | None,
        *,
        mode: str = "train",
        axes: tp.Mapping[str, float | int] | None = None,
    ) -> dict[str, float | int]:
        """Compute automatic ``wall_s`` and cumulative ``tokens`` axes merged with caller ``axes``."""
        if self.wall_start_t is None:
            self.wall_start_t = time.monotonic()
        tokens_seen = float(self.tokens_seen)
        saw_token_metric = False

        if mode == "train" and isinstance(metrics, tp.Mapping):
            token_updated = False
            for cum_key in ("train/tokens_seen", "tokens_seen"):
                if cum_key in metrics and metrics[cum_key] is not None:
                    ok, val = to_scalar(metrics[cum_key], read_array=self._read_array)
                    if ok and math.isfinite(val) and val >= 0.0:
                        tokens_seen = max(tokens_seen, float(val))
                        self.tokens_seen = tokens_seen
                        saw_token_metric = True
                        token_updated = True
                        break
            if not token_updated:
                for step_key in (
                    "tokens_per_step",
                    "train/tokens_per_step",
                    "agent_flow/action_tokens",
                    "train/agent_flow/action_tokens",
                    "num_items_in_batch",
                    "train/num_items_in_batch",
                ):
                    if step_key in metrics and metrics[step_key] is not None:
                        ok, val = to_scalar(metrics[step_key], read_array=self._read_array)
                        if ok and math.isfinite(val) and val >= 0.0:
                            tokens_seen += float(val)
                            self.tokens_seen = tokens_seen
                            saw_token_metric = True
                            token_updated = True
                            break
            if not token_updated:
                for fallback_cum_key in ("train/visited_tokens", "visited_tokens"):
                    if fallback_cum_key in metrics and metrics[fallback_cum_key] is not None:
                        ok, val = to_scalar(metrics[fallback_cum_key], read_array=self._read_array)
                        if ok and math.isfinite(val) and val >= 0.0:
                            tokens_seen = max(tokens_seen, float(val))
                            self.tokens_seen = tokens_seen
                            saw_token_metric = True
                            token_updated = True
                            break
            if (
                not token_updated
                and "performance/total_tokens" in metrics
                and metrics["performance/total_tokens"] is not None
            ):
                ok, val = to_scalar(metrics["performance/total_tokens"], read_array=self._read_array)
                if ok and math.isfinite(val) and val >= 0.0:
                    tokens_seen += float(val)
                    self.tokens_seen = tokens_seen
                    saw_token_metric = True

        merged_axes: dict[str, float | int] = {"wall_s": max(0.0, float(time.monotonic() - self.wall_start_t))}
        if saw_token_metric or tokens_seen > 0.0:
            merged_axes["tokens"] = tokens_seen
        if axes is not None:
            merged_axes.update(axes)
        return merged_axes

    def _log_histogram_tuple(
        self,
        run: tp.Any,
        key: str,
        bin_counts: tp.Any,
        bin_edges: tp.Any,
        step: int,
        *,
        axes: dict[str, float] | None = None,
    ) -> None:
        """Record a pre-binned ``(bin_counts, bin_edges)`` histogram on an Eyvan run safely."""
        counts_f = flatten_floats(bin_counts, read_array=self._read_array)
        edges_f = flatten_floats(bin_edges, read_array=self._read_array)
        if not counts_f or not edges_f:
            return
        axes_kwargs = {"axes": axes} if axes else {}
        if 1 <= len(counts_f) <= MAX_HIST_BINS and len(edges_f) == len(counts_f) + 1:
            if (
                all(math.isfinite(c) and c >= 0.0 for c in counts_f)
                and all(math.isfinite(e) for e in edges_f)
                and all(edges_f[i + 1] > edges_f[i] for i in range(len(counts_f)))
            ):
                count_list = [round(c) for c in counts_f]
                run.histogram(key, counts=count_list, edges=edges_f, step=step, **axes_kwargs)
                return

        samples = histogram_tuple_to_samples(counts_f, edges_f)
        if samples:
            run.histogram(key, values=samples, step=step, **axes_kwargs)

    def log_metrics(
        self,
        metrics: tp.Mapping[str, tp.Any],
        step: int,
        log_as: tp.Literal["summary", "config"] | None = None,
        *,
        axes: tp.Mapping[str, float | int] | None = None,
    ) -> None:
        """Log scalars, histograms, summaries/config, and rank-0 progress to Eyvan without raising."""
        run = self.ensure_run()
        should_report_progress = self._should_report_progress(log_as)
        if run is None and not should_report_progress:
            return

        step_int = coerce_int(step, minimum=0, clamp_min=True, allow_float_round=True, read_array=self._read_array)
        if step_int is None:
            step_int = 0

        if log_as == "summary":
            if run is not None:
                try:
                    sanitized = {
                        sanitize_key(k): normalize_meta_value(v, read_array=self._read_array)
                        for k, v in metrics.items()
                        if v is not None
                    }
                    if sanitized:
                        run.summary(**sanitized)
                except Exception as exc:
                    warnings.warn(f"Failed to log summary metrics to Eyvan: {exc}", stacklevel=2)
            return

        if log_as == "config":
            if run is not None:
                try:
                    sanitized = {
                        sanitize_key(k): normalize_meta_value(v, read_array=self._read_array)
                        for k, v in metrics.items()
                        if v is not None
                    }
                    if sanitized:
                        run.config(sanitized)
                except Exception as exc:
                    warnings.warn(f"Failed to log config metrics to Eyvan: {exc}", stacklevel=2)
            return

        clean_axes = sanitize_axes(axes, read_array=self._read_array)
        scalars: dict[str, float] = {}
        hist_tuples: list[tuple[str, tp.Any, tp.Any]] = []
        hist_arrays: list[tuple[str, tp.Any]] = []

        for key, value in metrics.items():
            if value is None:
                continue
            try:
                skey = sanitize_key(key)
                is_scalar, scalar_val = to_scalar(value, read_array=self._read_array)
                if is_scalar:
                    scalars[skey] = scalar_val
                    continue
                if run is None:
                    continue
                if isinstance(value, tuple) and len(value) == 2:
                    bin_counts, bin_edges = value
                    if (isinstance(bin_counts, list | tuple) or _is_array_like(bin_counts)) and (
                        isinstance(bin_edges, list | tuple) or _is_array_like(bin_edges)
                    ):
                        hist_tuples.append((skey, bin_counts, bin_edges))
                        continue
                if isinstance(value, list | tuple) or _is_array_like(value):
                    hist_arrays.append((skey, value))
            except Exception as exc:
                warnings.warn(f"Failed to prepare metric {key!r} for Eyvan: {exc}", stacklevel=2)

        if run is not None:
            if scalars:
                try:
                    if clean_axes:
                        run.log(scalars, step=step_int, axes=clean_axes)
                    else:
                        run.log(scalars, step=step_int)
                except Exception as exc:
                    warnings.warn(f"Failed to log scalar metrics to Eyvan: {exc}", stacklevel=2)
            for skey, bin_counts, bin_edges in hist_tuples:
                try:
                    self._log_histogram_tuple(run, skey, bin_counts, bin_edges, step_int, axes=clean_axes)
                except Exception as exc:
                    warnings.warn(f"Failed to log histogram {skey!r} to Eyvan: {exc}", stacklevel=2)
            for skey, raw_values in hist_arrays:
                try:
                    flat_vals = flatten_floats(raw_values, read_array=self._read_array)
                    if flat_vals:
                        if clean_axes:
                            run.histogram(skey, values=flat_vals, step=step_int, axes=clean_axes)
                        else:
                            run.histogram(skey, values=flat_vals, step=step_int)
                except Exception as exc:
                    warnings.warn(f"Failed to log array histogram {skey!r} to Eyvan: {exc}", stacklevel=2)

        if should_report_progress and self._is_rank_zero_for_progress():
            report_fn = self._get_progress_reporter()
            if callable(report_fn):
                raw_total = self._resolve_progress_total_steps()
                total: int | None = None
                if raw_total is not None and is_real_int(raw_total):
                    candidate_total = int(raw_total)
                    if candidate_total >= 0:
                        total = max(candidate_total, step_int)
                finite_scalars = {k: v for k, v in scalars.items() if math.isfinite(v)}
                try:
                    report_fn(step=step_int, total=total, metrics=finite_scalars)
                except Exception as exc:
                    warnings.warn(f"Failed to report progress to Eyvan: {exc}", stacklevel=2)

    def log_summary(self, payload: tp.Mapping[str, tp.Any]) -> None:
        """Write sanitized summary key/value pairs to an already-active Eyvan run without raising."""
        if not payload:
            return
        run = self.active_run
        if run is None or not hasattr(run, "summary"):
            return
        try:
            sanitized: dict[str, tp.Any] = {}
            for key, value in payload.items():
                if value is None:
                    continue
                norm = normalize_meta_value(value, read_array=self._read_array)
                if norm is None:
                    continue
                if isinstance(norm, float) and not math.isfinite(norm):
                    continue
                sanitized[sanitize_key(key)] = norm
            if sanitized:
                run.summary(**sanitized)
        except Exception as exc:
            logger.debug("Failed to record Eyvan summary metadata: %s", exc)

    def log_checkpoint(
        self,
        checkpoint_path: str,
        step: int,
        *,
        is_temporary: bool = False,
    ) -> None:
        """Record checkpoint save metadata onto the active Eyvan run summary."""
        if not checkpoint_path:
            return
        self.checkpoints_saved += 1
        summary_data: dict[str, tp.Any] = {
            "last_checkpoint_path": str(checkpoint_path),
            "last_checkpoint_step": max(int(step), 0),
            "checkpoints_saved": self.checkpoints_saved,
        }
        if not is_temporary:
            summary_data["checkpoint_path"] = str(checkpoint_path)
        self.log_summary(summary_data)

    def log_eval_summary(self, eval_metrics: tp.Mapping[str, tp.Any]) -> None:
        """Cache and forward finite scalar evaluation summary metrics to the active Eyvan run."""
        if not isinstance(eval_metrics, tp.Mapping):
            return
        finite_eval: dict[str, float] = {}
        for key, value in eval_metrics.items():
            if value is None:
                continue
            ok, scalar = to_scalar(value, read_array=self._read_array)
            if ok and math.isfinite(scalar):
                finite_eval[str(key)] = float(scalar)
        if not finite_eval:
            return
        self.last_eval_summary_metrics = dict(finite_eval)
        self.log_summary(finite_eval)

    def log_final_summary(
        self,
        *,
        final_step: tp.Any = None,
        checkpoint_path: str | None = None,
        final_eval_metrics: tp.Mapping[str, tp.Any] | None = None,
        stop_reason: str | None = None,
    ) -> None:
        """Record terminal step, checkpoint, throughput, and eval summary metadata before closing."""
        if self.active_run is None:
            return
        summary_data: dict[str, tp.Any] = {}
        if final_step is not None:
            ok_step, step_val = to_scalar(final_step, read_array=self._read_array)
            if ok_step and math.isfinite(step_val):
                summary_data["final_step"] = max(int(step_val), 0)
        if isinstance(checkpoint_path, str) and checkpoint_path.strip() and checkpoint_path.strip() != "SAVING_SKIPPED":
            summary_data["checkpoint_path"] = checkpoint_path.strip()
        if math.isfinite(self.tokens_seen) and self.tokens_seen > 0.0:
            summary_data["total_tokens_seen"] = float(self.tokens_seen)
        if self.wall_start_t is not None:
            summary_data["wall_time_s"] = max(0.0, float(time.monotonic() - self.wall_start_t))
        if isinstance(stop_reason, str) and stop_reason.strip():
            summary_data["stop_reason"] = stop_reason.strip()
        eval_source = final_eval_metrics or self.last_eval_summary_metrics
        if isinstance(eval_source, tp.Mapping):
            for key, value in eval_source.items():
                if value is None:
                    continue
                ok, scalar = to_scalar(value, read_array=self._read_array)
                if ok and math.isfinite(scalar):
                    summary_data[str(key)] = float(scalar)
        if summary_data:
            self.log_summary(summary_data)

    def log_table(
        self,
        key: str,
        columns: tp.Sequence[str],
        rows: tp.Sequence[tp.Sequence[tp.Any]],
        *,
        step: int,
        stringify: tp.Callable[[tp.Any], str] = str,
    ) -> bool:
        """Record a bounded table snapshot on the active Eyvan run without raising."""
        if not rows or not columns:
            return False
        eyvan_run = self.ensure_run()
        if eyvan_run is None:
            return False
        bounded_columns = [str(col)[:MAX_KEY_LEN] for col in list(columns)[:TABLE_MAX_COLUMNS]]
        col_count = len(bounded_columns)
        bounded_rows: list[list[tp.Any]] = []
        for row in list(rows)[:TABLE_MAX_ROWS]:
            sanitized_row: list[tp.Any] = []
            for cell in list(row)[:col_count]:
                if cell is None or isinstance(cell, bool | int | float | str):
                    sanitized_row.append(cell)
                elif _is_array_like(cell):
                    norm = normalize_meta_value(cell, read_array=self._read_array)
                    if isinstance(norm, bool | int | float | str):
                        sanitized_row.append(norm)
                    else:
                        sanitized_row.append(stringify(cell))
                else:
                    sanitized_row.append(stringify(cell))
            bounded_rows.append(sanitized_row)
        try:
            eyvan_run.table(
                key,
                bounded_rows,
                columns=bounded_columns,
                step=max(int(step), 0),
            )
            return True
        except Exception as exc:
            logger.debug("Failed to log table %r to Eyvan: %s", key, exc)
            return False

    # ---- RL & agentic dashboard primitives -------------------------------

    def log_completions(
        self,
        prompt: str,
        responses: tp.Sequence[str],
        *,
        rewards: tp.Any = None,
        advantages: tp.Any = None,
        group: str | int | None = None,
        answer: str | None = None,
        tokens: tp.Any = None,
        kl: tp.Any = None,
        truncated: tp.Any = None,
        policy_version: int | None = None,
        step: int | None = None,
    ) -> bool:
        """Record one LLM-RL completion group on the active Eyvan run without raising."""
        run = self.ensure_run()
        if run is None or getattr(run, "finished", False) or not getattr(run, "active", True):
            return False
        try:
            raw_responses = coerce_sequence(responses, read_array=self._read_array)
            if not raw_responses:
                return False
            response_texts = [sanitize_utf8_text(item, MAX_TEXT_LEN) for item in raw_responses[:MAX_GROUP_SIZE]]
            size = len(response_texts)
            prompt_text = sanitize_utf8_text(prompt, MAX_TEXT_LEN)
            answer_text = sanitize_utf8_text(answer, MAX_TEXT_LEN) if answer is not None else None

            clean_rewards: tp.Any = None
            if rewards is not None:
                if isinstance(rewards, tp.Mapping):
                    clean_components: dict[str, list[float]] = {}
                    for comp_name, comp_vals in rewards.items():
                        seq = coerce_sequence(comp_vals, read_array=self._read_array)
                        if seq is None or len(seq) < size:
                            continue
                        skey = sanitize_key(comp_name)
                        col: list[float] = []
                        for val in seq[:size]:
                            ok, fval = to_scalar(val, read_array=self._read_array)
                            col.append(fval if ok else math.nan)
                        clean_components[skey] = col
                    clean_rewards = clean_components or None
                else:
                    seq = coerce_sequence(rewards, read_array=self._read_array)
                    if seq is not None and len(seq) >= size:
                        clean_rewards = [
                            fval if ok else math.nan
                            for ok, fval in (to_scalar(val, read_array=self._read_array) for val in seq[:size])
                        ]

            clean_advantages: list[float] | None = None
            if advantages is not None:
                seq = coerce_sequence(advantages, read_array=self._read_array)
                if seq is not None and len(seq) >= size:
                    clean_advantages = [
                        fval if ok else math.nan
                        for ok, fval in (to_scalar(val, read_array=self._read_array) for val in seq[:size])
                    ]

            clean_tokens: list[int | None] | None = None
            if tokens is not None:
                seq = coerce_sequence(tokens, read_array=self._read_array)
                if seq is not None and len(seq) >= size:
                    clean_tokens = [
                        coerce_int(val, minimum=0, clamp_min=True, allow_float_round=True, read_array=self._read_array)
                        for val in seq[:size]
                    ]

            clean_kl: list[float | None] | None = None
            if kl is not None:
                seq = coerce_sequence(kl, read_array=self._read_array)
                if seq is not None and len(seq) >= size:
                    clean_kl = []
                    for val in seq[:size]:
                        if val is None:
                            clean_kl.append(None)
                        else:
                            ok, fval = to_scalar(val, read_array=self._read_array)
                            clean_kl.append(fval if (ok and math.isfinite(fval)) else None)

            clean_truncated: list[bool] | None = None
            if truncated is not None:
                seq = coerce_sequence(truncated, read_array=self._read_array)
                if seq is not None and len(seq) >= size:
                    clean_truncated = [bool(v) for v in seq[:size]]

            clean_group = sanitize_text_label(group, MAX_LABEL_LEN)
            clean_policy_version = coerce_int(policy_version, minimum=0, read_array=self._read_array)
            clean_step = coerce_int(step, minimum=0, clamp_min=True, read_array=self._read_array)

            run.completions(
                prompt_text,
                response_texts,
                rewards=clean_rewards,
                advantages=clean_advantages,
                group=clean_group,
                answer=answer_text,
                tokens=clean_tokens,
                kl=clean_kl,
                truncated=clean_truncated,
                policy_version=clean_policy_version,
                step=clean_step,
            )
            return True
        except Exception as exc:
            warnings.warn(f"Failed to log completions to Eyvan: {exc}", stacklevel=2)
            return False

    def log_episode(
        self,
        ret: tp.Any,
        length: int | None = None,
        *,
        success: bool | None = None,
        kind: str = "train",
        actor: str | int | None = None,
        env: str | None = None,
        seed: int | None = None,
        policy_version: int | None = None,
        learner_version: int | None = None,
        checkpoint: str | None = None,
        step: int | None = None,
        axes: tp.Mapping[str, tp.Any] | None = None,
        extra: tp.Mapping[str, tp.Any] | None = None,
    ) -> bool:
        """Record one completed RL episode on the active Eyvan run without raising."""
        run = self.ensure_run()
        if (
            run is None
            or getattr(run, "finished", False)
            or not getattr(run, "episodes_active", getattr(run, "active", True))
        ):
            return False
        try:
            ok_ret, ret_val = to_scalar(ret, read_array=self._read_array)
            if not ok_ret:
                return False
            clean_length = coerce_int(
                length, minimum=0, clamp_min=True, allow_float_round=True, read_array=self._read_array
            )
            clean_success = None if success is None else bool(success)
            clean_kind = kind if kind in EPISODE_KINDS else "train"
            clean_actor = sanitize_text_label(actor, MAX_ACTOR_LEN)
            clean_env = sanitize_text_label(env, MAX_ENV_LEN)
            clean_seed = coerce_int(seed, minimum=MIN_INT64, maximum=MAX_INT64, read_array=self._read_array)
            clean_policy_version = coerce_int(policy_version, minimum=0, read_array=self._read_array)
            clean_learner_version = coerce_int(learner_version, minimum=0, read_array=self._read_array)
            clean_checkpoint = sanitize_text_label(checkpoint, MAX_CHECKPOINT_LEN)
            clean_step = coerce_int(step, minimum=0, clamp_min=True, read_array=self._read_array)
            clean_axes = sanitize_axes(axes, read_array=self._read_array)
            clean_extra = sanitize_extra(extra, read_array=self._read_array)

            run.episode(
                ret_val,
                clean_length,
                success=clean_success,
                kind=clean_kind,
                actor=clean_actor,
                env=clean_env,
                seed=clean_seed,
                policy_version=clean_policy_version,
                learner_version=clean_learner_version,
                checkpoint=clean_checkpoint,
                step=clean_step,
                axes=clean_axes,
                extra=clean_extra,
            )
            return True
        except Exception as exc:
            warnings.warn(f"Failed to log episode to Eyvan: {exc}", stacklevel=2)
            return False

    def log_episodes(
        self,
        episodes: tp.Sequence[TrackedEpisode | tp.Mapping[str, tp.Any]],
        *,
        kind: str = "train",
        env: str | None = None,
        policy_version: int | None = None,
        learner_version: int | None = None,
        step: int | None = None,
        axes: tp.Mapping[str, tp.Any] | None = None,
    ) -> int:
        """Record a batch of episodes (either :class:`TrackedEpisode` objects or dicts)."""
        if not episodes or not self.enabled:
            return 0
        count = 0
        for item in episodes:
            if isinstance(item, TrackedEpisode):
                ep_len = len(item.turns) if item.num_steps is None else int(item.num_steps)
                ep_success = (
                    bool(math.isfinite(float(item.reward)) and float(item.reward) > 0.0)
                    if item.success is None
                    else bool(item.success)
                )
                ok = self._emit_episode(
                    item.reward,
                    ep_len,
                    success=ep_success,
                    kind=kind,
                    env=item.env or env,
                    policy_version=policy_version,
                    learner_version=learner_version,
                    step=step,
                    axes=axes,
                    extra=item.extra,
                )
            elif isinstance(item, tp.Mapping):
                ret_val = item.get("ret", item.get("reward", 0.0))
                ok = self._emit_episode(
                    ret_val,
                    item.get("length"),
                    success=item.get("success"),
                    kind=str(item.get("kind", kind)),
                    actor=item.get("actor"),
                    env=item.get("env", env),
                    seed=item.get("seed"),
                    policy_version=item.get("policy_version", policy_version),
                    learner_version=item.get("learner_version", learner_version),
                    checkpoint=item.get("checkpoint"),
                    step=item.get("step", step),
                    axes=item.get("axes", axes),
                    extra=item.get("extra"),
                )
            else:
                ok = False
            if ok:
                count += 1
        return count

    def log_rollout(
        self,
        steps: tp.Any = None,
        *,
        tracks: tp.Mapping[str, tp.Any] | None = None,
        actions: tp.Any = None,
        action_names: tp.Any = None,
        every: int = 1,
        episode_id: str | int | None = None,
        actor: str | int | None = None,
        env: str | None = None,
        kind: str = "train",
        policy_version: int | None = None,
        step: int | None = None,
        axes: tp.Mapping[str, tp.Any] | None = None,
    ) -> bool:
        """Record a sampled RL trajectory on the active Eyvan run without raising."""
        run = self.ensure_run()
        if (
            run is None
            or getattr(run, "finished", False)
            or not getattr(run, "episodes_active", getattr(run, "active", True))
        ):
            return False
        try:
            raw_tracks: dict[str, list[tp.Any]] = {}
            raw_actions: list[tp.Any] | None = None

            if steps is not None:
                step_rows = coerce_sequence(steps, read_array=self._read_array)
                if not step_rows:
                    return False
                step_rows = step_rows[:MAX_ROLLOUT_STEPS]
                track_order: list[str] = []
                step_has_action = False
                for row in step_rows:
                    if not isinstance(row, tp.Mapping):
                        return False
                    for key in row:
                        if key == "action":
                            step_has_action = True
                            continue
                        if key not in track_order:
                            track_order.append(key)
                for key in track_order:
                    skey = sanitize_key(key)
                    if skey not in raw_tracks and len(raw_tracks) >= MAX_TRACKS:
                        continue
                    raw_tracks[skey] = [row.get(key) for row in step_rows]
                if actions is None and step_has_action:
                    raw_actions = [row.get("action") for row in step_rows]

            if tracks is not None and isinstance(tracks, tp.Mapping):
                for key, vals in tracks.items():
                    seq = coerce_sequence(vals, read_array=self._read_array)
                    if seq is None or not seq:
                        continue
                    skey = sanitize_key(key)
                    if skey not in raw_tracks and len(raw_tracks) >= MAX_TRACKS:
                        continue
                    raw_tracks[skey] = seq[:MAX_ROLLOUT_STEPS]

            if actions is not None:
                seq = coerce_sequence(actions, read_array=self._read_array)
                if seq is not None and seq:
                    raw_actions = seq[:MAX_ROLLOUT_STEPS]

            lengths = [len(vals) for vals in raw_tracks.values()]
            if raw_actions is not None:
                lengths.append(len(raw_actions))
            if not lengths:
                return False
            common_len = min(min(lengths), MAX_ROLLOUT_STEPS)
            if common_len < 1:
                return False

            clean_tracks: dict[str, list[float | None]] = {}
            for skey, vals in raw_tracks.items():
                encoded: list[float | None] = []
                valid_track = True
                for val in vals[:common_len]:
                    if val is None:
                        encoded.append(None)
                        continue
                    ok, fval = to_scalar(val, read_array=self._read_array)
                    if not ok:
                        valid_track = False
                        break
                    encoded.append(fval)
                if valid_track:
                    clean_tracks[skey] = encoded

            raw_action_names = (
                coerce_sequence(action_names, read_array=self._read_array) if action_names is not None else None
            )
            clean_actions: list[int | None] | None = None
            clean_action_names: list[str] | None = None
            if raw_actions is not None:
                clean_actions, clean_action_names = normalize_rollout_actions(
                    raw_actions[:common_len],
                    raw_action_names,
                    read_array=self._read_array,
                )
            elif raw_action_names is not None:
                clean_action_names = [
                    (sanitize_utf8_text(str(name).strip(), MAX_ACTION_NAME_LEN) or "action")
                    for name in raw_action_names[:MAX_ACTION_NAMES]
                ]

            if not clean_tracks and clean_actions is None:
                return False

            clean_every = coerce_int(every, minimum=1, clamp_min=True, read_array=self._read_array) or 1
            clean_episode_id = sanitize_text_label(episode_id, MAX_LABEL_LEN)
            clean_actor = sanitize_text_label(actor, MAX_ACTOR_LEN)
            clean_env = sanitize_text_label(env, MAX_ENV_LEN)
            clean_kind = kind if kind in EPISODE_KINDS else "train"
            clean_policy_version = coerce_int(policy_version, minimum=0, read_array=self._read_array)
            clean_step = coerce_int(step, minimum=0, clamp_min=True, read_array=self._read_array)
            clean_axes = sanitize_axes(axes, read_array=self._read_array)

            return bool(
                run.rollout(
                    tracks=clean_tracks or None,
                    actions=clean_actions,
                    action_names=clean_action_names,
                    every=clean_every,
                    episode_id=clean_episode_id,
                    actor=clean_actor,
                    env=clean_env,
                    kind=clean_kind,
                    policy_version=clean_policy_version,
                    step=clean_step,
                    axes=clean_axes,
                )
            )
        except Exception as exc:
            warnings.warn(f"Failed to log rollout to Eyvan: {exc}", stacklevel=2)
            return False

    def log_histogram(
        self,
        key: str,
        values: tp.Any,
        *,
        step: int | None = None,
        bins: int = 64,
        axes: tp.Mapping[str, tp.Any] | None = None,
    ) -> bool:
        """Record a numeric distribution histogram on the active Eyvan run without raising."""
        run = self.ensure_run()
        if run is None or getattr(run, "finished", False) or not getattr(run, "active", True):
            return False
        if values is None:
            return False
        try:
            flat = flatten_floats(values, read_array=self._read_array)
            if not flat:
                return False
            skey = sanitize_key(key)
            clean_bins = coerce_int(bins, minimum=1, maximum=MAX_HIST_BINS, clamp_min=True, read_array=self._read_array)
            clean_bins = clean_bins or 64
            clean_step = coerce_int(step, minimum=0, clamp_min=True, read_array=self._read_array)
            clean_axes = sanitize_axes(axes, read_array=self._read_array)
            if clean_axes:
                run.histogram(skey, values=flat, step=clean_step, bins=clean_bins, axes=clean_axes)
            else:
                run.histogram(skey, values=flat, step=clean_step, bins=clean_bins)
            return True
        except Exception as exc:
            warnings.warn(f"Failed to log histogram {key!r} to Eyvan: {exc}", stacklevel=2)
            return False

    def log_distributions(
        self,
        distributions: tp.Mapping[str, tp.Any],
        *,
        step: int | None = None,
        bins: int = 64,
        axes: tp.Mapping[str, tp.Any] | None = None,
    ) -> int:
        """Record multiple numeric distributions as Eyvan histograms in one call."""
        if not distributions or not self.enabled:
            return 0
        count = 0
        for key, values in distributions.items():
            if values is None:
                continue
            if self._emit_histogram(key, values, step=step, bins=bins, axes=axes):
                count += 1
        return count

    # ---- overridable emission hooks (used by framework subclasses) -------

    def _emit_episode(self, ret: tp.Any, length: int | None = None, **kwargs: tp.Any) -> bool:
        return self.log_episode(ret, length, **kwargs)

    def _emit_rollout(self, steps: tp.Any = None, **kwargs: tp.Any) -> bool:
        return self.log_rollout(steps, **kwargs)

    def _emit_completions(self, prompt: str, responses: tp.Sequence[str], **kwargs: tp.Any) -> bool:
        return self.log_completions(prompt, responses, **kwargs)

    def _emit_histogram(self, key: str, values: tp.Any, **kwargs: tp.Any) -> bool:
        return self.log_histogram(key, values, **kwargs)

    # ---- high-level unified RL & agentic batch entry points --------------

    def log_rl_batch(
        self,
        *,
        step: int,
        prompts: tp.Sequence[object],
        completions: tp.Sequence[object],
        rewards: tp.Any,
        advantages: tp.Any,
        completion_mask: tp.Any,
        rewards_per_func: tp.Any = None,
        reward_func_names: tp.Sequence[str] = (),
        reward_weights: tp.Any = None,
        completion_lengths: tp.Any = None,
        ref_per_token_logps: tp.Any = None,
        old_per_token_logps: tp.Any = None,
        rollout_logps: tp.Any = None,
        kl: tp.Any = None,
        kl_estimator: str = "k3",
        values: tp.Any = None,
        truncated_flags: tp.Sequence[bool] = (),
        generation_factor: int = 1,
        has_environment_feedback: bool = False,
        active_is_ratios: tp.Any = None,
        policy_version: int | None = None,
        max_groups: int = MAX_COMPLETION_GROUPS_PER_STEP,
        reward_dist_key: str = "rl/reward_dist",
        extra_distributions: tp.Mapping[str, tp.Any] | None = None,
        stringify: tp.Callable[[tp.Any], str] = str,
    ) -> None:
        """Log single-turn RL completion groups and distributions (GRPO, GSPO, PPO, RLOO, ...)."""
        if not self.enabled:
            return
        try:
            cur_step = max(0, int(step))
            resolved_pv = cur_step if policy_version is None else max(0, int(policy_version))

            rewards_list = flatten_floats(rewards, read_array=self._read_array)
            adv_mat = coerce_float_matrix(advantages, read_array=self._read_array)
            mask_mat = coerce_float_matrix(completion_mask, read_array=self._read_array)
            if rewards_list is None or adv_mat is None or mask_mat is None:
                return
            adv_rows, adv_shape = adv_mat
            mask_rows, mask_shape = mask_mat
            if len(mask_shape) == 1:
                mask_rows = [[m] for m in mask_rows[0]]
                mask_shape = (len(mask_rows), 1)
            n_rows = mask_shape[0]

            if completion_lengths is not None:
                comp_len_list = flatten_floats(completion_lengths, read_array=self._read_array)
                if comp_len_list is None or len(comp_len_list) != n_rows:
                    comp_len_list = [sum(row) for row in mask_rows]
            else:
                comp_len_list = [sum(row) for row in mask_rows]
            denoms = [max(sum(row), 1.0) for row in mask_rows]

            if len(adv_shape) == 2 and adv_shape == mask_shape:
                seq_adv = [
                    sum(a * m for a, m in zip(a_row, m_row, strict=True)) / denoms[i]
                    for i, (a_row, m_row) in enumerate(zip(adv_rows, mask_rows, strict=True))
                ]
                active_adv = [
                    a
                    for a_row, m_row in zip(adv_rows, mask_rows, strict=True)
                    for a, m in zip(a_row, m_row, strict=True)
                    if m > 0.0
                ]
                if not active_adv:
                    active_adv = list(seq_adv)
            else:
                seq_adv = [val for row in adv_rows for val in row]
                active_adv = list(seq_adv)

            per_comp_kl: list[float] | None = None
            active_kl: list[float] | None = None
            if kl is not None:
                kl_mat = coerce_float_matrix(kl, read_array=self._read_array)
                if kl_mat is not None:
                    kl_rows, kl_shape = kl_mat
                    if len(kl_shape) == 2 and kl_shape == mask_shape:
                        per_comp_kl = [
                            sum(k * m for k, m in zip(k_row, m_row, strict=True)) / denoms[i]
                            for i, (k_row, m_row) in enumerate(zip(kl_rows, mask_rows, strict=True))
                        ]
                        active_kl = [
                            k
                            for k_row, m_row in zip(kl_rows, mask_rows, strict=True)
                            for k, m in zip(k_row, m_row, strict=True)
                            if m > 0.0
                        ] or list(per_comp_kl)
                    else:
                        per_comp_kl = [val for row in kl_rows for val in row]
                        active_kl = list(per_comp_kl)
            else:
                policy_logps = old_per_token_logps if old_per_token_logps is not None else rollout_logps
                if ref_per_token_logps is not None and policy_logps is not None:
                    kl_list = compute_per_episode_kl(
                        policy_logps,
                        ref_per_token_logps,
                        mask_rows,
                        kl_estimator=kl_estimator,
                        read_array=self._read_array,
                    )
                    if kl_list:
                        per_comp_kl = [math.nan if v is None else float(v) for v in kl_list]
                        active_kl = list(per_comp_kl)

            pf_mat = (
                coerce_float_matrix(rewards_per_func, read_array=self._read_array)
                if rewards_per_func is not None
                else None
            )
            pf_rows = pf_mat[0] if (pf_mat is not None and len(pf_mat[1]) == 2) else None
            num_cols = pf_mat[1][1] if (pf_mat is not None and len(pf_mat[1]) == 2) else 0
            reward_names = resolve_unique_reward_names(
                reward_func_names,
                num_cols,
                has_environment_feedback=has_environment_feedback,
            )

            weights_list: list[float] | None = None
            if num_cols > 0:
                if reward_weights is not None:
                    raw_w = flatten_floats(reward_weights, read_array=self._read_array)
                    if raw_w is not None:
                        if has_environment_feedback and len(raw_w) == num_cols - 1:
                            raw_w = [*raw_w, 1.0]
                        if len(raw_w) == num_cols:
                            weights_list = raw_w
                if weights_list is None:
                    weights_list = [1.0] * num_cols

            group_size = max(int(generation_factor), 1)
            comp_list = list(completions)
            prompt_list = list(prompts)
            usable_rows = min(len(rewards_list), len(comp_list))
            num_groups = min(usable_rows // group_size, max(int(max_groups), 0))

            for group_idx in range(num_groups):
                start = group_idx * group_size
                end = start + group_size
                if start < len(prompt_list):
                    raw_prompt = prompt_list[start]
                elif group_idx < len(prompt_list):
                    raw_prompt = prompt_list[group_idx]
                else:
                    raw_prompt = ""
                prompt_text = stringify(raw_prompt) or "<prompt>"
                responses = [stringify(item) for item in comp_list[start:end]]
                group_totals = rewards_list[start:end]
                group_rewards = align_weighted_reward_components(
                    group_totals,
                    pf_rows[start:end] if pf_rows is not None and num_cols > 0 else None,
                    reward_names,
                    weights_list,
                )
                group_kl = per_comp_kl[start:end] if per_comp_kl is not None else None
                group_trunc = list(truncated_flags[start:end]) if len(truncated_flags) >= end else None
                self._emit_completions(
                    prompt_text,
                    responses,
                    rewards=group_rewards,
                    advantages=seq_adv[start:end],
                    group=f"s{cur_step}-g{group_idx}",
                    tokens=comp_len_list[start:end],
                    kl=group_kl,
                    truncated=group_trunc,
                    policy_version=resolved_pv,
                    step=cur_step,
                )

            distributions: dict[str, tp.Any] = {
                reward_dist_key: rewards_list,
                "rl/advantage_dist": active_adv,
                "rl/completion_length_dist": comp_len_list,
            }
            if active_kl is not None:
                distributions["rl/kl_dist"] = active_kl
            if values is not None:
                val_mat = coerce_float_matrix(values, read_array=self._read_array)
                if val_mat is not None:
                    val_rows, val_shape = val_mat
                    if len(val_shape) == 2 and val_shape == mask_shape:
                        active_vals = [
                            v
                            for v_row, m_row in zip(val_rows, mask_rows, strict=True)
                            for v, m in zip(v_row, m_row, strict=True)
                            if m > 0.0
                        ]
                        distributions["rl/value_dist"] = active_vals or [v for row in val_rows for v in row]
                    else:
                        distributions["rl/value_dist"] = [v for row in val_rows for v in row]
            if active_is_ratios is not None:
                is_vals = flatten_floats(active_is_ratios, read_array=self._read_array)
                if is_vals:
                    distributions["rl/icepop_ratio_dist"] = is_vals
            if extra_distributions:
                distributions.update(extra_distributions)

            self.log_distributions(distributions, step=cur_step)
        except Exception as exc:
            logger.warning("Eyvan RL batch logging failed (%s): %s", type(exc).__name__, exc)

    def log_agentic_episodes(
        self,
        episodes: tp.Sequence[TrackedEpisode],
        *,
        step: int,
        is_train: bool = True,
        env_name: str | None = None,
        policy_version: int | None = None,
        advantages: tp.Any = None,
        comp_mask: tp.Any = None,
        policy_logps: tp.Any = None,
        ref_logps: tp.Any = None,
        kl_estimator: str | None = None,
        reward_dist_values: tp.Any = None,
        length_dist_key: str = "rl/action_tokens_dist",
        icepop_active_ratios: tp.Any = None,
        max_rollouts: int = MAX_ROLLOUTS_PER_STEP,
        max_completion_groups: int = MAX_COMPLETION_GROUPS_PER_STEP,
        extra_distributions: tp.Mapping[str, tp.Any] | None = None,
    ) -> None:
        """Log multi-turn / agentic RL episodes, sampled rollouts, grouped completions, and distributions.

        Tracks monotonic ``env_turns`` and ``action_tokens`` counters on
        ``self.total_turns`` / ``self.total_action_tokens`` during training steps
        (even when Eyvan tracking is disabled) so counters stay deterministic.
        """
        if not episodes:
            return

        step_counts = [max(0, len(ep.turns) if ep.num_steps is None else int(ep.num_steps)) for ep in episodes]
        action_tok_counts = [max(0, int(ep.action_tokens)) for ep in episodes]

        total_turns_before = int(self.total_turns)
        total_action_before = int(self.total_action_tokens)
        if not self.enabled:
            if is_train:
                self.total_turns = total_turns_before + sum(step_counts)
                self.total_action_tokens = total_action_before + sum(action_tok_counts)
            return

        try:
            cur_step = max(0, int(step))
            resolved_pv = cur_step if policy_version is None else max(0, int(policy_version))
            kind = "train" if is_train else "eval"
            default_env = (env_name or "agent").strip()[:MAX_ENV_LEN]

            mask_mat = coerce_float_matrix(comp_mask, read_array=self._read_array) if comp_mask is not None else None
            adv_mat = coerce_float_matrix(advantages, read_array=self._read_array) if advantages is not None else None
            if adv_mat is None:
                ep_advantages = [0.0] * len(episodes)
                adv_hist_values: list[float] = list(ep_advantages)
            else:
                adv_rows, adv_shape = adv_mat
                if mask_mat is not None and len(adv_shape) == 2 and adv_shape == mask_mat[1]:
                    mask_rows = mask_mat[0]
                    ep_advantages = []
                    active_adv: list[float] = []
                    for idx in range(len(episodes)):
                        row_vals = [
                            a for a, m in zip(adv_rows[idx], mask_rows[idx], strict=True) if m > 0.0 and math.isfinite(a)
                        ]
                        ep_advantages.append(sum(row_vals) / len(row_vals) if row_vals else 0.0)
                        for a, m in zip(adv_rows[idx], mask_rows[idx], strict=True):
                            if m > 0.0:
                                active_adv.append(a)
                    adv_hist_values = active_adv if active_adv else list(ep_advantages)
                else:
                    flat_adv = [v for row in adv_rows for v in row]
                    ep_advantages = flat_adv[: len(episodes)]
                    adv_hist_values = list(ep_advantages)

            # 1. Record every episode with monotonically advancing cumulative axes.
            cum_turns = total_turns_before
            cum_action_tokens = total_action_before
            for idx, ep in enumerate(episodes):
                ep_turns_n = step_counts[idx]
                ep_act_n = action_tok_counts[idx]
                if is_train:
                    cum_turns += ep_turns_n
                    cum_action_tokens += ep_act_n
                ep_reward = float(ep.reward)
                ep_success = (
                    bool(math.isfinite(ep_reward) and ep_reward > 0.0) if ep.success is None else bool(ep.success)
                )
                ep_env = (ep.env or default_env).strip()[:MAX_ENV_LEN] or default_env
                ep_axes = {"env_turns": float(cum_turns), "action_tokens": float(cum_action_tokens)}
                self._emit_episode(
                    ep_reward,
                    ep_turns_n,
                    success=ep_success,
                    kind=kind,
                    env=ep_env,
                    policy_version=resolved_pv,
                    learner_version=cur_step,
                    step=cur_step,
                    axes=ep_axes,
                    extra=ep.extra,
                )
            if is_train:
                self.total_turns = cum_turns
                self.total_action_tokens = cum_action_tokens
            batch_axes = {"env_turns": float(cum_turns), "action_tokens": float(cum_action_tokens)}

            # 2. Sample up to `max_rollouts` non-empty trajectories (best, worst, then remaining).
            eligible_indices = [idx for idx, ep in enumerate(episodes) if len(ep.turns) > 0]
            rollout_indices = select_rollout_sample_indices(
                [float(ep.reward) for ep in episodes],
                eligible_indices,
                cap=max_rollouts,
            )
            for idx in rollout_indices:
                ep = episodes[idx]
                turns = ep.turns[:MAX_ROLLOUT_STEPS]
                if not turns:
                    continue
                tracks: dict[str, list[float | None]] = {
                    "reward": [float(t.reward) for t in turns],
                    "action_tokens": [float(t.action_tokens) for t in turns],
                    "terminated": [1.0 if t.terminated else 0.0 for t in turns],
                    "truncated": [1.0 if t.truncated else 0.0 for t in turns],
                }
                if any(t.obs_tokens is not None for t in turns):
                    tracks["obs_tokens"] = [0.0 if t.obs_tokens is None else float(t.obs_tokens) for t in turns]
                if any(t.mean_logprob is not None for t in turns):
                    tracks["mean_logprob"] = [t.mean_logprob for t in turns]
                action_ids, action_names = encode_action_labels([t.action_text for t in turns])
                ep_env = (ep.env or default_env).strip()[:MAX_ENV_LEN] or default_env
                ep_id = ep.episode_id or f"s{cur_step}-e{idx}"
                self._emit_rollout(
                    tracks=tracks,
                    actions=action_ids,
                    action_names=action_names,
                    episode_id=ep_id,
                    env=ep_env,
                    kind=kind,
                    policy_version=resolved_pv,
                    step=cur_step,
                    axes=batch_axes,
                )

            # 3. Compute optional per-episode KL locally.
            per_ep_kl: list[float | None] | None = None
            if ref_logps is not None and policy_logps is not None and mask_mat is not None:
                est = self._resolve_kl_estimator(kl_estimator)
                computed_kl = compute_per_episode_kl(
                    policy_logps,
                    ref_logps,
                    mask_mat[0],
                    kl_estimator=est,
                    read_array=self._read_array,
                )
                if len(computed_kl) == len(episodes):
                    per_ep_kl = computed_kl

            # 4. Log up to `max_completion_groups` grouped multi-turn completions.
            grouped: dict[str | int, list[int]] = {}
            for idx, ep in enumerate(episodes):
                grouped.setdefault(ep.group_key, []).append(idx)
            group_prefix = f"s{cur_step}" if is_train else f"eval-s{cur_step}"
            for grp_key, grp_indices in list(grouped.items())[: max(0, int(max_completion_groups))]:
                grp_indices = grp_indices[:MAX_GROUP_SIZE]
                if not grp_indices:
                    continue
                first_ep = episodes[grp_indices[0]]
                prompt_text = first_ep.prompt_text
                responses = [clip_text(episodes[i].response_text, limit=MAX_TEXT_LEN) for i in grp_indices]

                if all(episodes[i].reward_components for i in grp_indices):
                    comp_keys: list[str] = []
                    for i in grp_indices:
                        for ck in episodes[i].reward_components or ():
                            if ck not in comp_keys:
                                comp_keys.append(ck)
                    grp_rewards: tp.Any = {
                        sanitize_key(ck): [
                            float((episodes[i].reward_components or {}).get(ck, 0.0)) for i in grp_indices
                        ]
                        for ck in comp_keys
                    }
                else:
                    grp_rewards = [float(episodes[i].reward) for i in grp_indices]

                grp_adv = [float(ep_advantages[i]) if i < len(ep_advantages) else 0.0 for i in grp_indices]
                grp_tokens = [action_tok_counts[i] for i in grp_indices]
                grp_trunc = [bool(episodes[i].truncated) for i in grp_indices]
                grp_kl = (
                    [per_ep_kl[i] for i in grp_indices]
                    if per_ep_kl is not None and any(per_ep_kl[i] is not None for i in grp_indices)
                    else None
                )
                grp_label = str(grp_key)
                if not grp_label.startswith(("p", "g")):
                    grp_label = f"g{grp_label}"
                self._emit_completions(
                    prompt_text,
                    responses,
                    rewards=grp_rewards,
                    advantages=grp_adv,
                    group=f"{group_prefix}-{grp_label}",
                    tokens=grp_tokens,
                    kl=grp_kl,
                    truncated=grp_trunc,
                    policy_version=resolved_pv,
                    step=cur_step,
                )

            # 5. Log RL distributions.
            reward_vals = reward_dist_values if reward_dist_values is not None else [float(ep.reward) for ep in episodes]
            distributions: dict[str, tp.Any] = {
                "rl/reward_dist": reward_vals,
                "rl/advantage_dist": adv_hist_values,
                "rl/episode_turns_dist": [float(c) for c in step_counts],
                length_dist_key: [float(c) for c in action_tok_counts],
            }
            if icepop_active_ratios is not None:
                is_vals = flatten_floats(icepop_active_ratios, read_array=self._read_array)
                if is_vals:
                    distributions["rl/icepop_ratio_dist"] = is_vals
            if extra_distributions:
                distributions.update(extra_distributions)

            self.log_distributions(distributions, step=cur_step, axes=batch_axes)
        except Exception as exc:
            logger.warning("Eyvan agentic telemetry logging failed (%s): %s", type(exc).__name__, exc)


__all__ = (
    "EPISODE_KINDS",
    "FINISH_STATUSES",
    "HISTOGRAM_MAX_SAMPLES",
    "MAX_ACTION_NAMES",
    "MAX_ACTION_NAME_LEN",
    "MAX_ACTOR_LEN",
    "MAX_CHECKPOINT_LEN",
    "MAX_COMPLETION_GROUPS_PER_STEP",
    "MAX_ENV_LEN",
    "MAX_EXTRA",
    "MAX_GROUP_SIZE",
    "MAX_HIST_BINS",
    "MAX_INT64",
    "MAX_KEY_LEN",
    "MAX_LABEL_LEN",
    "MAX_NAME_LEN",
    "MAX_OBS_PREVIEW_CHARS",
    "MAX_ROLLOUTS_PER_STEP",
    "MAX_ROLLOUT_STEPS",
    "MAX_TAGS",
    "MAX_TAG_LEN",
    "MAX_TEXT_LEN",
    "MAX_TRACKS",
    "MIN_INT64",
    "TABLE_MAX_COLUMNS",
    "TABLE_MAX_ROWS",
    "VALID_VISIBILITIES",
    "EyvanTracker",
    "ReadArrayFn",
    "TrackedEpisode",
    "TrackedTurn",
    "align_weighted_reward_components",
    "clear_auto_caches",
    "clip_text",
    "close_run",
    "coerce_float_matrix",
    "coerce_int",
    "coerce_sequence",
    "compute_icepop_active_ratios",
    "compute_per_episode_kl",
    "default_read_array",
    "detect_gcp_context",
    "encode_action_labels",
    "flatten_floats",
    "histogram_tuple_to_samples",
    "in_workload_env",
    "is_bfloat16_dtype",
    "is_complex_dtype",
    "is_real_dtype",
    "is_real_int",
    "is_real_number",
    "normalize_meta_value",
    "normalize_rollout_actions",
    "normalize_visibility",
    "resolve_default_tracking_uri",
    "resolve_unique_reward_names",
    "sanitize_axes",
    "sanitize_extra",
    "sanitize_key",
    "sanitize_slug",
    "sanitize_tags",
    "sanitize_text_label",
    "sanitize_utf8_text",
    "select_rollout_sample_indices",
    "to_scalar",
)
