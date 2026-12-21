# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Framework-agnostic unified :class:`EyvanTracker` for training, RL, and evaluation loops.

Standard library only - transparently accepts Python primitives/lists, NumPy
arrays, PyTorch tensors, and JAX arrays via duck-typing or a custom ``read_array``.
"""

from __future__ import annotations

import collections.abc
import functools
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
from contextlib import suppress
from dataclasses import dataclass

from eyvan.track import _format as fmt
from eyvan.track import _rich, _run, _store
from eyvan.track._format import ensure

logger = logging.getLogger(__name__)

VALID_VISIBILITIES: frozenset[str] = frozenset(_run.VALID_VISIBILITIES)
EPISODE_KINDS: frozenset[str] = frozenset(fmt.EPISODE_KINDS)
FINISH_STATUSES: frozenset[str] = frozenset(fmt.FINISH_STATUSES)

MAX_ROLLOUTS_PER_STEP = MAX_COMPLETION_GROUPS_PER_STEP = 8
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

_TRACKING_URI_ENV = fmt.TRACKING_URI_ENV
_WORKLOAD_ID_ENV = "EYVAN_WORKLOAD_ID"
_KEY_RE = _rich._KEY
_KEY_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_./-]+")
_SLASH_RE = re.compile(r"/{2,}")
_SLUG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SLUG_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PRIMITIVES = (bool, int, float, str, bytes, bytearray, list, tuple, dict, set)
_NON_SEQ = (str, bytes, bytearray, tp.Mapping, complex)
_FLOAT_TYPE_SET = frozenset((float,))

_INIT_LOCK = threading.Lock()
_GCP_CONTEXT_LOCK = threading.Lock()
_GCP_CONTEXT_CACHE: dict[int, tp.Any] = {}
_TOKEN_AXIS_GROUPS = (
    ("max", ("train/tokens_seen", "tokens_seen")),
    ("add", ("tokens_per_step", "train/tokens_per_step", "agent_flow/action_tokens")),
    ("add", ("train/agent_flow/action_tokens", "num_items_in_batch", "train/num_items_in_batch")),
    ("max", ("train/visited_tokens", "visited_tokens")),
    ("add", ("performance/total_tokens",)),
)
_EP_KEYS = tuple("success actor env seed policy_version learner_version checkpoint step axes extra".split())

_Any = tp.Any
_OptStr = str | None
_OptInt = int | None
_Map = tp.Mapping[str, _Any]
_OptMap = tp.Mapping[str, _Any] | None
_Seq = tp.Sequence[_Any]
ReadArrayFn: tp.TypeAlias = tp.Callable[[_Any], tuple[bool, _Any]]
_OptArr = ReadArrayFn | None


@dataclass(frozen=True)
class TrackedTurn:
    """Normalized per-turn telemetry for multi-turn or agentic RL rollouts."""

    reward: float = 0.0
    action_text: str = ""
    action_tokens: int = 0
    obs_tokens: _OptInt = None
    terminated: bool = False
    truncated: bool = False
    mean_logprob: float | None = None


@dataclass(frozen=True)
class TrackedEpisode:
    """Normalized multi-turn or agentic RL episode for :meth:`EyvanTracker.log_agentic_episodes`."""

    reward: float
    turns: tuple[TrackedTurn, ...] = ()
    num_steps: _OptInt = None
    action_tokens: int = 0
    truncated: bool = False
    success: bool | None = None
    env: _OptStr = None
    group_key: str | int = 0
    episode_id: _OptStr = None
    prompt_text: str = ""
    response_text: str = ""
    extra: _OptMap = None
    reward_components: tp.Mapping[str, float] | None = None


def _dt_info(v: _Any) -> tuple[str, bool]:
    if (dt := getattr(v, "dtype", None)) is None:
        return "", True
    nm = str(dt).lower()
    real = "complex" not in nm and (
        any(t in nm for t in ("bfloat16", "float", "int", "bool")) or getattr(dt, "kind", None) in "biuf"
    )
    return nm, real


def _is_arr(v: _Any) -> bool:
    return not isinstance(v, (*_PRIMITIVES, complex)) and any(callable(getattr(v, a, None)) for a in ("tolist", "item"))


def default_read_array(value: _Any) -> tuple[bool, _Any]:
    """Read an arbitrary Python/NumPy/PyTorch/JAX value safely without requiring ML packages."""
    if isinstance(value, complex):
        return False, None
    if value is None or isinstance(value, _PRIMITIVES):
        return True, value
    if getattr(value, "is_fully_addressable", True) is False:
        sh = getattr(value, "sharding", None)
        if not getattr(value, "is_fully_replicated", False) or (sh and not getattr(sh, "has_addressable_devices", True)):
            return False, None
    if "complex" in _dt_info(value)[0]:
        return False, None
    for attr in ("detach", "cpu"):
        if callable(fn := getattr(value, attr, None)):
            with suppress(Exception):
                value = fn()
    if "bfloat16" in _dt_info(value)[0]:
        for attr, args in (("astype", ("float32",)), ("float", ())):
            if callable(fn := getattr(value, attr, None)):
                with suppress(Exception):
                    return True, fn(*args)
    return True, value


def _host(v: _Any, ra: _OptArr = None, *, real: bool = False) -> tuple[bool, _Any]:
    ok, raw = (default_read_array if ra is None else ra)(v)
    if not ok or raw is None or isinstance(raw, complex):
        return False, None
    nm, is_r = _dt_info(raw)
    return (False, None) if ("complex" in nm or (real and not is_r)) else (True, raw)


def _unwrap(v: _Any, *, no_bool: bool = False) -> tuple[bool, _Any]:
    sz = getattr(v, "size", None)
    size = (fn() if callable(fn := getattr(v, "numel", None)) else None) if callable(sz) else sz
    ndim = getattr(v, "ndim", None)
    (dts, is_r) = _dt_info(v)
    if (ndim is not None and size is not None and ndim != 0 and size != 1) or (
        dts and (not is_r or (no_bool and "bool" in dts))
    ):
        return False, None
    if "bfloat16" in dts:
        with suppress(Exception):
            return True, float(v)
    if ndim is not None and size is not None and callable(rs := getattr(v, "reshape", None)):
        with suppress(Exception):
            v = rs(())
    if callable(it := getattr(v, "item", None)):
        with suppress(Exception):
            return True, it()
    return False, None


def _is_scalar_of(v: _Any, types: tuple[type, ...]) -> bool:
    if isinstance(v, bool | complex):
        return False
    if isinstance(v, types):
        return True
    if _is_arr(v) and getattr(v, "ndim", 0) == 0:
        ok, sc = _unwrap(v, no_bool=True)
        return ok and isinstance(sc, types) and not isinstance(sc, bool)
    return False


def is_real_number(value: _Any) -> bool:
    """Return True for real numeric scalars, excluding booleans and complex numbers."""
    return _is_scalar_of(value, (int, float))


def to_scalar(value: _Any, *, read_array: _OptArr = None) -> tuple[bool, float]:
    """Extract a Python float from a scalar or 0-d/size-1 array."""
    if (vt := type(value)) is float:
        return True, tp.cast(float, value)
    if vt is int or isinstance(value, bool | int | float):
        return True, float(tp.cast(float, value))
    if value is None or isinstance(value, str | bytes | bytearray | complex):
        return False, 0.0
    ok, host = _host(value, read_array)
    if ok and not isinstance(host, bool | int | float):
        ok, host = _unwrap(host)
    return (True, float(host)) if (ok and isinstance(host, bool | int | float)) else (False, 0.0)


def coerce_int(
    value: _Any,
    *,
    minimum: _OptInt = None,
    maximum: int = MAX_INT64,
    clamp_min: bool = False,
    allow_float_round: bool = False,
    read_array: _OptArr = None,
) -> _OptInt:
    """Coerce a Python/NumPy/PyTorch/JAX scalar into a bounded int, rejecting bools and complex values."""
    if value is None or isinstance(value, bool | str | bytes | bytearray | complex):
        return None
    if type(value) is int:
        res = value
    else:
        ok, host = _host(value, read_array)
        if ok and _is_arr(host):
            ok, host = _unwrap(host, no_bool=True)
        if not ok or isinstance(host, bool):
            return None
        if isinstance(host, int):
            res = int(host)
        elif isinstance(host, float) and math.isfinite(host) and (allow_float_round or host.is_integer()):
            res = round(host) if allow_float_round else int(host)
        else:
            return None
    return (minimum if clamp_min else None) if (minimum is not None and res < minimum) else min(res, maximum)


def coerce_sequence(value: _Any, *, read_array: _OptArr = None) -> list[_Any] | None:
    """Coerce a 1-D or N-D array/sequence (excluding strings/mappings/complex arrays) into a flat list."""
    if value is None or isinstance(value, _NON_SEQ) or not (res := _host(value, read_array))[0]:
        return None
    host = res[1]
    if callable(getattr(host, "tolist", None)):
        if "bfloat16" in _dt_info(host)[0] and callable(a := getattr(host, "astype", None)):
            with suppress(Exception):
                host = a("float32")
        if not isinstance(raw := host.tolist(), list):
            return [raw]
        flat = []
        stack = [raw]
        while stack:
            item = stack.pop()
            if isinstance(item, list | tuple):
                stack.extend(reversed(item))
            else:
                flat.append(item)
        return flat
    return list(host) if isinstance(host, list | tuple | collections.abc.Iterable) else None


def _row_floats(seq: _Seq, ra: _OptArr) -> list[float] | None:
    out = []
    for elem in seq:
        ok, fv = to_scalar(elem, read_array=ra)
        if not ok:
            return None
        out.append(fv)
    return out


def _float_matrix(value: _Any, ra: _OptArr = None) -> tuple[list[list[float]], tuple[int, ...]] | None:
    if value is None or isinstance(value, _NON_SEQ) or not (res := _host(value, ra, real=True))[0]:
        return None
    host = res[1]
    raw = host.tolist() if callable(getattr(host, "tolist", None)) else host
    raw = list(raw) if isinstance(raw, tuple) else raw
    if not isinstance(raw, list):
        ok, fv = to_scalar(raw, read_array=ra)
        return ([[fv]], ()) if ok else None
    if not raw:
        return [], (0,)
    if isinstance(raw[0], list | tuple):
        rows = []
        nc = None
        for row in raw:
            if not isinstance(row, list | tuple) or (nc is not None and len(row) != nc):
                return None
            if (fr := _row_floats(row, ra)) is None:
                return None
            nc = len(row)
            rows.append(fr)
        return rows, (len(rows), nc or 0)
    return ([vec], (len(vec),)) if (vec := _row_floats(raw, ra)) is not None else None


def _flat_floats(value: _Any, ra: _OptArr = None) -> list[float] | None:
    if value is None or isinstance(value, _NON_SEQ) or not (res := _host(value, ra, real=True))[0]:
        return None
    host = res[1]
    if (seq := coerce_sequence(host)) is None:
        ok, fv = to_scalar(host)
        return [fv] if ok else None
    return _row_floats(seq, None)


def normalize_meta_value(value: _Any, *, read_array: _OptArr = None) -> _Any:
    """Convert array/tensor/scalar values into host-native JSON-friendly values."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    ok, host = _host(value, read_array)
    if not ok:
        return None
    if _is_arr(host):
        sz = getattr(host, "size", None)
        size = (fn() if callable(fn := getattr(host, "numel", None)) else None) if callable(sz) else sz
        if getattr(host, "ndim", None) == 0 or size == 1:
            ok_i, item = _unwrap(host)
            return item if ok_i else None
        if callable(getattr(host, "tolist", None)):
            return host.tolist()
    return host


def normalize_visibility(
    value: _Any, *, field_name: str = "visibility"
) -> tp.Literal["private", "shared", "team"] | None:
    """Validate and normalize an Eyvan run visibility string."""
    if value is None:
        return None
    msg = f"`{field_name}` must be a string when provided, got {type(value).__name__}: {value!r}"
    ensure(isinstance(value, str), msg, TypeError)
    if not (cleaned := value.strip().lower()):
        return None
    ensure(cleaned in VALID_VISIBILITIES, f"`{field_name}` must be one of ('private', 'shared', 'team'), got {value!r}")
    return tp.cast(tp.Literal["private", "shared", "team"], cleaned)


def sanitize_slug(value: _Any, fallback: str = "eyvan") -> str:
    """Sanitize a project or scope identifier to Eyvan's slug pattern."""
    if value is None:
        return fallback
    slug = _SLUG_UNSAFE_RE.sub("-", str(value).strip()).strip("-._")[:MAX_KEY_LEN]
    return slug if slug and slug not in {".", ".."} and _SLUG_RE.fullmatch(slug) else fallback


@functools.lru_cache(maxsize=4096)
def _sanitize_str_key(key: str) -> str:
    if _KEY_RE.fullmatch(raw := key.strip()):
        return raw
    if not (san := _SLASH_RE.sub("/", _KEY_UNSAFE_RE.sub("_", raw)).strip("_")):
        return "metric"
    if len(san) > MAX_KEY_LEN:
        san = f"{san[: MAX_KEY_LEN - 9]}_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"
    return san if _KEY_RE.fullmatch(san) else "metric"


def sanitize_key(key: _Any) -> str:
    """Sanitize a metric/histogram/config key to Eyvan's ``[A-Za-z0-9_./-]{1,128}`` regex."""
    return _sanitize_str_key(key) if type(key) is str else _sanitize_str_key(str(key))


def sanitize_tags(tags: tp.Iterable[_Any] | None, *, default_tags: tp.Iterable[str] = ()) -> tuple[str, ...]:
    """Merge default tags with caller tags, deduplicating within 64-tag / 64-char limits."""
    seen = set()
    out = []
    for raw in (*default_tags, *(tags or ())):
        if raw is not None and (tag := str(raw).strip()[:MAX_TAG_LEN].strip()) and tag not in seen:
            seen.add(tag)
            out.append(tag)
            if len(out) >= MAX_TAGS:
                break
    return tuple(out)


def sanitize_utf8_text(value: _Any, limit: int) -> str:
    """Coerce text to strict UTF-8 (replacing lone surrogates) and clip to ``limit`` characters."""
    return str(value).encode("utf-8", errors="replace").decode("utf-8")[:limit]


def clip_text(text: _Any, limit: int = MAX_TEXT_LEN) -> str:
    """Return a UTF-8-safe string bounded to ``limit`` characters with ellipsis on truncation."""
    s = "" if text is None else str(text).encode("utf-8", errors="replace").decode("utf-8")
    return (s[: max(0, limit - 3)] + "..." if limit >= 3 else s[:limit]) if len(s) > limit else s


def sanitize_text_label(value: _Any, limit: int) -> _OptStr:
    """Coerce an optional short label into a non-empty bounded UTF-8 string."""
    if value is None or isinstance(value, bool) or "bool" in _dt_info(value)[0]:
        return None
    return sanitize_utf8_text(str(value).strip(), limit) or None


def _san_num_map(mapping: _OptMap, ra: _OptArr = None, cap: _OptInt = None) -> dict[str, float] | None:
    if not isinstance(mapping, tp.Mapping):
        return None
    cleaned: dict[str, float] = {}
    for k, raw in mapping.items():
        if raw is not None and (res := to_scalar(raw, read_array=ra))[0] and math.isfinite(res[1]):
            if cap is None or sanitize_key(k) in cleaned or len(cleaned) < cap:
                cleaned[sanitize_key(k)] = float(res[1])
    return cleaned or None


def sanitize_axes(axes: _OptMap, *, read_array: _OptArr = None) -> dict[str, float] | None:
    """Sanitize extra Eyvan x-axes to ``{valid_key: finite_float}`` or ``None``."""
    return _san_num_map(axes, read_array)


def sanitize_extra(extra: _OptMap, *, read_array: _OptArr = None) -> dict[str, float] | None:
    """Sanitize episode ``extra`` fields to at most 32 valid finite numeric keys."""
    return _san_num_map(extra, read_array, MAX_EXTRA)


def _clean_action_names(raw: _Seq) -> list[str]:
    return [sanitize_utf8_text(str(n).strip(), MAX_ACTION_NAME_LEN) or "action" for n in raw[:MAX_ACTION_NAMES]]


def _index_palette(
    labels: tp.Iterable[_OptStr], init: list[str] | None = None, *, overflow: _OptStr = None
) -> tuple[list[_OptInt], list[str]]:
    pal = list(init or ())
    cap = MAX_ACTION_NAMES - 1 if overflow is not None else MAX_ACTION_NAMES
    out = []
    imap = {n: i for i, n in enumerate(pal)}
    for lbl in labels:
        if lbl is None:
            out.append(None)
        elif (idx := imap.get(lbl)) is not None:
            out.append(idx)
        elif len(pal) < cap:
            imap[lbl] = len(pal)
            pal.append(lbl)
            out.append(imap[lbl])
        elif overflow is None:
            out.append(MAX_ACTION_NAMES - 1)
        else:
            if (idx := imap.get(overflow)) is None:
                idx = min(len(pal), MAX_ACTION_NAMES - 1)
                if idx == len(pal):
                    pal.append(overflow)
                else:
                    pal[idx] = overflow
                imap[overflow] = idx
            out.append(idx)
    return out, pal


def normalize_rollout_actions(
    raw_actions: list[_Any], raw_action_names: list[_Any] | None, *, read_array: _OptArr = None
) -> tuple[list[_OptInt], list[str] | None]:
    """Normalize rollout actions to integer indices plus optional bounded ``action_names``."""
    san = _clean_action_names(raw_action_names) if raw_action_names is not None else None
    ints: list[_OptInt] = []
    for item in raw_actions:
        if item is None:
            ints.append(None)
        elif (c := coerce_int(item, minimum=MIN_INT64, maximum=MAX_INT64, read_array=read_array)) is None:
            break
        else:
            ints.append(c)
    else:
        return ints, san
    lbls = [
        None if x is None else (sanitize_utf8_text(str(x).strip(), MAX_ACTION_NAME_LEN) or "action") for x in raw_actions
    ]
    indexed, pal = _index_palette(lbls, san, overflow="other")
    return indexed, pal or None


def encode_action_labels(raw_texts: tp.Sequence[str]) -> tuple[list[int], list[str]]:
    """Map per-turn action strings into Eyvan int action IDs and bounded ``action_names``."""
    lbls = [
        sanitize_utf8_text(" ".join(str(r or "").split()), MAX_ACTION_NAME_LEN).strip() or f"turn_{i}"
        for i, r in enumerate(raw_texts)
    ]
    ids, names = _index_palette(lbls)
    return tp.cast(list[int], ids), names


def histogram_tuple_to_samples(
    bin_counts: _Any, bin_edges: _Any, *, max_samples: int = HISTOGRAM_MAX_SAMPLES, read_array: _OptArr = None
) -> list[float]:
    """Convert pre-binned ``(bin_counts, bin_edges)`` to a bounded list of float samples."""
    c_raw = _flat_floats(bin_counts, read_array)
    e_raw = _flat_floats(bin_edges, read_array)
    if not c_raw or not e_raw or (n_bins := min(len(c_raw), max(len(e_raw) - 1, 0))) == 0:
        return []
    counts = [max(round(c), 0) if math.isfinite(c) else 0 for c in c_raw[:n_bins]]
    if (total := sum(counts)) <= 0:
        return []
    if total > max_samples:
        scale = max_samples / float(total)
        nz = [i for i, c in enumerate(counts) if c > 0]
        preserve = len(nz) <= max_samples
        scaled = [max(1, round(c * scale)) if (preserve and c > 0) else round(c * scale) for c in counts]
        if (excess := sum(scaled) - max_samples) > 0:
            floor = 1 if preserve else 0
            for idx in sorted(range(n_bins), key=lambda i: scaled[i], reverse=True):
                if excess <= 0:
                    break
                take = min(max(scaled[idx] - (floor if counts[idx] > 0 else 0), 0), excess)
                scaled[idx] -= take
                excess -= take
        if sum(scaled) == 0 and nz:
            for idx in nz[:: max(1, len(nz) // max_samples)][:max_samples]:
                scaled[idx] = 1
        counts = scaled
    return [0.5 * (e_raw[i] + e_raw[i + 1]) for i, cnt in enumerate(counts) if cnt > 0 for _ in range(cnt)]


def close_run(run: _Any, *, status: str = "finished") -> None:
    """Best-effort flush, finish, and thread join for an Eyvan tracking run handle."""
    if run is None:
        return
    with suppress(Exception):
        if not getattr(run, "finished", False):
            run.finish(status=status if status in FINISH_STATUSES else "finished")
    th = getattr(run, "_thread", None)
    if isinstance(th, threading.Thread) and th.is_alive() and th is not threading.current_thread():
        with suppress(Exception):
            th.join(timeout=1.0)


def in_workload_env() -> bool:
    """Return True when running inside an Eyvan workload with tracking env configured."""
    return bool(os.environ.get(_TRACKING_URI_ENV, "").strip() or os.environ.get(_WORKLOAD_ID_ENV, "").strip())


def clear_auto_caches() -> None:
    """Clear process-level Eyvan auto-detection and key caches (used by tests)."""
    with _GCP_CONTEXT_LOCK:
        _GCP_CONTEXT_CACHE.clear()
    _sanitize_str_key.cache_clear()


def _load_storage(loader: tp.Callable[[], _Any] | None) -> _Any:
    if loader is not None:
        return loader()
    with suppress(ImportError):
        import eyvan.storage as st

        return st
    return None


def detect_gcp_context(*, storage_loader: tp.Callable[[], _Any] | None = None) -> _Any:
    """Safely fetch and cache ``eyvan.storage.detect_gcp_context()`` without raising."""
    if not callable(detect_fn := getattr(_load_storage(storage_loader), "detect_gcp_context", None)):
        return None
    key = id(detect_fn)
    with _GCP_CONTEXT_LOCK:
        if key in _GCP_CONTEXT_CACHE:
            return _GCP_CONTEXT_CACHE[key]
    ctx = None
    with suppress(Exception):
        ctx = detect_fn()
    with _GCP_CONTEXT_LOCK:
        if len(_GCP_CONTEXT_CACHE) >= 64:
            _GCP_CONTEXT_CACHE.clear()
        _GCP_CONTEXT_CACHE[key] = ctx
    return ctx


def resolve_default_tracking_uri(
    *, explicit_uri: _OptStr, project: str, org: str = "default", storage_loader: tp.Callable[[], _Any] | None = None
) -> _OptStr:
    """Resolve the Eyvan tracking scope URI with bare-root normalization and bucket discovery."""
    storage = _load_storage(storage_loader)
    cand = explicit_uri if isinstance(explicit_uri, str) and explicit_uri.strip() else None
    if cand := (cand or os.environ.get(_TRACKING_URI_ENV, "").strip()):
        known = _store.collect_known_store_roots(default_local_store=_run.DEFAULT_LOCAL_STORE, storage=storage)
        return _store.scope_tracking_uri(cand, project=project, org=org, known_store_roots=known)
    if callable(resolver := getattr(storage, "resolve_default_tracking_uri", None)):
        with suppress(Exception):
            resolved = resolver(project=project, org=org, allow_create=False)
            return resolved.strip() if isinstance(resolved, str) and resolved.strip() else None
    return None


def compute_icepop_active_ratios(
    is_ratio: _Any, active_mask: _Any, *, read_array: _OptArr = None
) -> tuple[list[float], float, float, float]:
    """Compute IcePop / importance-sampling ratio stats over active action tokens."""
    m_mat = _float_matrix(active_mask, read_array)
    r_mat = _float_matrix(is_ratio, read_array)
    if m_mat is None or r_mat is None:
        return [], 0.0, 0.0, 0.0
    (mr, ms) = m_mat
    (rr, rs) = r_mat
    active = []
    if len(ms) == 2 and rs == ms:
        active = [rr[i][j] for i in range(ms[0]) for j in range(ms[1]) if mr[i][j] > 0.0]
    elif len(ms) == 2 and rs in ((ms[0],), (ms[0], 1), ()):
        for i in range(ms[0]):
            v = rr[0][0] if not rs else (rr[0][i] if len(rs) == 1 else rr[i][0])
            active.extend([v] * sum(m > 0.0 for m in mr[i]))
    elif len(ms) == 1 and rs == ms:
        active = [r for m, r in zip(mr[0], rr[0], strict=True) if m > 0.0]
    if not active:
        return [], 0.0, 0.0, 0.0
    fin = [v for v in active if math.isfinite(v)]
    mean_v, max_v = (sum(fin) / len(fin), max(fin)) if fin else (0.0, 0.0)
    return active, mean_v, max_v, sum(v == 0.0 for v in active) / len(active)


def compute_per_episode_kl(
    policy_logps: _Any, ref_logps: _Any, active_mask: _Any, kl_estimator: str = "k3", *, read_array: _OptArr = None
) -> list[float | None]:
    """Compute per-episode mean KL over active action tokens in float64 precision."""
    mats = [_float_matrix(a, read_array) for a in (policy_logps, ref_logps, active_mask)]
    if any(m is None for m in mats):
        return []
    (pr_all, ps), (rr_all, rs), (mr_all, ms) = tp.cast(_Any, mats)
    if not (ps == rs == ms):
        return []
    est = str(kl_estimator or "k3").lower()
    out = []
    for pr, rr, mr in zip(pr_all, rr_all, mr_all, strict=True):
        vals = []
        for p, r, m in zip(pr, rr, mr, strict=True):
            if m <= 0.0:
                continue
            d = r - p
            c = max(-80.0, min(80.0, r - p))
            tok = -d if est == "k1" else (0.5 * d * d if est == "k2" else d * d if est == "l2" else math.exp(c) - c - 1)
            if math.isfinite(tok):
                vals.append(tok)
        out.append(sum(vals) / len(vals) if vals else None)
    return out


def select_rollout_sample_indices(
    rewards: tp.Sequence[float], eligible_indices: tp.Sequence[int], cap: int = MAX_ROLLOUTS_PER_STEP
) -> list[int]:
    """Select up to ``cap`` episode indices prioritizing best reward, worst reward, then remaining."""
    if not eligible_indices or cap <= 0:
        return []
    sel: list[int] = []
    if fin := [i for i in eligible_indices if math.isfinite(float(rewards[i]))]:
        best = max(fin, key=lambda i: (float(rewards[i]), -i))
        worst = min(fin, key=lambda i: (float(rewards[i]), i))
        sel.extend((best, worst) if worst != best and cap > 1 else (best,))
    return list(dict.fromkeys([*sel, *eligible_indices]))[:cap]


def align_weighted_reward_components(
    group_totals: _Any,
    rewards_pf_slice: _Any,
    reward_names: tp.Sequence[str],
    weights: _Any,
    *,
    read_array: _OptArr = None,
) -> _Any:
    """Return weighted per-component rewards dict when components sum to ``group_totals``."""
    if not reward_names or rewards_pf_slice is None or weights is None:
        return group_totals
    totals = _flat_floats(group_totals, read_array)
    w_list = _flat_floats(weights, read_array)
    pf_mat = _float_matrix(rewards_pf_slice, read_array)
    if totals is None or pf_mat is None or w_list is None:
        return group_totals
    (pf_rows, pf_sh) = pf_mat
    nc = len(reward_names)
    if len(pf_sh) != 2 or pf_sh[0] != len(totals) or pf_sh[1] < nc or len(w_list) < nc:
        return group_totals
    cols: list[list[float]] = [[] for _ in range(nc)]
    for ri, tot in enumerate(totals):
        fin = math.isfinite(tot)
        rsum = 0.0
        for ci in range(nc):
            w = pf_rows[ri][ci] * w_list[ci]
            cell = math.nan if not fin else (0.0 if math.isnan(w) else w)
            cols[ci].append(cell)
            rsum += cell if fin else 0.0
        bad_f = fin and (not math.isfinite(rsum) or not math.isclose(rsum, tot, rel_tol=1e-4, abs_tol=1e-5))
        if bad_f or (not fin and math.isfinite(rsum)):
            return group_totals
    return {n: cols[i] for i, n in enumerate(reward_names)}


def _masked_series(
    mat: tuple[list[list[float]], tuple[int, ...]],
    m_rows: list[list[float]],
    m_sh: tuple[int, ...],
    denoms: list[float] | None = None,
    *,
    finite_only: bool = False,
) -> tuple[list[float], list[float]]:
    rows, sh = mat
    if len(sh) == 2 and sh == m_sh:
        if finite_only:
            per_seq = []
            for vr, mr in zip(rows, m_rows, strict=True):
                rv = [v for v, m in zip(vr, mr, strict=True) if m > 0.0 and math.isfinite(v)]
                per_seq.append(sum(rv) / len(rv) if rv else 0.0)
        else:
            assert denoms is not None
            per_seq = [
                sum(v * m for v, m in zip(vr, mr, strict=True)) / d
                for vr, mr, d in zip(rows, m_rows, denoms, strict=True)
            ]
        active = [v for vr, mr in zip(rows, m_rows, strict=True) for v, m in zip(vr, mr, strict=True) if m > 0.0]
        return per_seq, (active or list(per_seq))
    flat = [v for row in rows for v in row]
    return flat, list(flat)


class EyvanTracker:
    """Unified, framework-agnostic Eyvan tracker for training, RL, and evaluation loops."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        uri: _OptStr = None,
        project: _OptStr = None,
        name: _OptStr = None,
        group: _OptStr = None,
        owner: _OptStr = None,
        visibility: _OptStr = None,
        experiment: _OptStr = None,
        tags: tp.Iterable[str] | None = None,
        default_tags: tp.Iterable[str] = (),
        config: _OptMap = None,
        flush_interval_s: float = 5.0,
        ranks: str = "zero",
        episode_ranks: _OptStr = None,
        environment: tp.Mapping[str, str] | None = None,
        report_progress: bool = True,
        max_steps: _OptInt = None,
        run: _Any = None,
        read_array: _OptArr = None,
    ) -> None:
        self._enabled_override = enabled
        self._uri = uri
        self._project = project
        self._name = name
        self._group = group
        self._owner = owner
        self._experiment = experiment
        self._visibility = normalize_visibility(visibility, field_name="visibility")
        self._tags = tuple(tags or ())
        self._default_tags = tuple(default_tags)
        self._config = dict(config) if isinstance(config, tp.Mapping) else None
        self._flush_interval_s = float(flush_interval_s)
        self._ranks = str(ranks or "zero")
        self._episode_ranks = episode_ranks
        self._environment = dict(environment) if isinstance(environment, tp.Mapping) else None
        self._report_progress = bool(report_progress)
        self._max_steps = max_steps
        self._read_array_fn: ReadArrayFn = default_read_array if read_array is None else read_array
        self._run = run
        self._owns_run = run is None
        self._init_failed = False
        self._finalizer = None
        self._clean_keys = set()
        self.wall_start_t = None
        self.tokens_seen = 0.0
        self.last_eval_summary_metrics = None
        self.total_turns = self.total_action_tokens = self.checkpoints_saved = 0

    def __enter__(self) -> EyvanTracker:
        self.ensure_run()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: _Any) -> None:
        del tb
        self.log_final_summary(stop_reason=exc_type.__name__ if exc_type is not None else None)
        st = "finished" if exc_type is None else ("aborted" if issubclass(exc_type, KeyboardInterrupt) else "failed")
        self.close(status=st)

    def _read_array(self, value: _Any) -> tuple[bool, _Any]:
        return self._read_array_fn(value)

    def _nn(self, v: _Any, *, clamp: bool = False, rnd: bool = False) -> _OptInt:
        return coerce_int(v, minimum=0, clamp_min=clamp, allow_float_round=rnd, read_array=self._read_array)

    @property
    def enabled(self) -> bool:
        return not self._init_failed and self._enabled_override is not False

    @property
    def run(self) -> _Any:
        return self._run

    @run.setter
    def run(self, value: _Any) -> None:
        self._run = value

    @property
    def active_run(self) -> _Any:
        return run if (run := self.run) is not None and not getattr(run, "finished", False) else None

    def _ready_run(self, *, episodes: bool = False) -> _Any:
        if (run := self.ensure_run()) is None or getattr(run, "finished", False):
            return None
        flag = (
            getattr(run, "episodes_active", getattr(run, "active", True)) if episodes else getattr(run, "active", True)
        )
        return run if flag else None

    def _get_eyvan_track_module(self) -> _Any:
        import eyvan.track as eyvan_track

        return eyvan_track

    def _get_progress_reporter(self) -> tp.Callable[..., _Any] | None:
        with suppress(Exception):
            from eyvan.worker.runtime.progress import report_progress

            return report_progress
        return None

    def _should_report_progress(self, log_as: _OptStr) -> bool:
        return log_as is None and self._report_progress

    def _is_rank_zero_for_progress(self) -> bool:
        env = self._environment if self._environment is not None else os.environ
        for key in ("EYVAN_DISTRIBUTED_PROCESS_ID", "JAX_PROCESS_ID", "RANK"):
            if raw := (env.get(key) or "").strip():
                with suppress(ValueError):
                    return int(raw) == 0
        return True

    def _resolve_progress_total_steps(self) -> _OptInt:
        return self._max_steps

    def _resolve_kl_estimator(self, kl_estimator: _OptStr) -> str:
        return str(kl_estimator or "k3")

    def _check_init_failed(self) -> bool:
        return self._init_failed

    def _mark_init_failed(self) -> None:
        self._init_failed = True

    def _register_finalizer(self, run: _Any) -> None:
        self._detach_finalizer()
        self._finalizer = weakref.finalize(self, close_run, run)

    def _detach_finalizer(self) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None

    def _preflight_store_writable(self, uri: _OptStr, *, project: str, org: str = "default") -> None:
        del uri, project, org

    def _log_active_banner(self, name: _Any, run_id: _Any, store_root: _Any) -> None:
        msg = "Eyvan tracking active: name=%s run_id=%s store=%s (view with `eyvan dashboard`)"
        logger.info(msg, name, run_id, store_root)

    def _prepare_start_kwargs(
        self, *, trainer: _Any = None, model: _Any = None, env_name: _OptStr = None
    ) -> tuple[dict[str, _Any], bool, int]:
        del trainer, model, env_name
        project = sanitize_slug(self._project or "eyvan", fallback="eyvan")
        fi = self._flush_interval_s
        flush = fi if (math.isfinite(fi) and fi > 0) else 5.0
        e_uri = self._uri if isinstance(self._uri, str) else None
        uri = resolve_default_tracking_uri(explicit_uri=e_uri, project=project)

        def _cn(v: _Any) -> _OptStr:
            return (
                sanitize_utf8_text(s, MAX_NAME_LEN).strip() or None if isinstance(v, str) and (s := v.strip()) else None
            )

        kw: dict[str, _Any] = {"name": _cn(self._name), "project": project, "group": _cn(self._group), "uri": uri}
        kw |= {"tags": sanitize_tags(self._tags, default_tags=self._default_tags), "config": self._config}
        kw |= {"ranks": self._ranks, "episode_ranks": self._episode_ranks or self._ranks}
        kw |= {"flush_interval_s": flush, "environment": self._environment}
        opt = (("owner", _cn(self._owner)), ("visibility", self._visibility), ("experiment", _cn(self._experiment)))
        kw |= {k: v for k, v in opt if v is not None}
        rank_num = 0 if self._is_rank_zero_for_progress() else 1
        return kw, (self._ranks == "all" or rank_num == 0), rank_num

    def ensure_run(self, *, trainer: _Any = None, model: _Any = None, env_name: _OptStr = None) -> _Any:
        """Lazily initialize and return the cached Eyvan :class:`~eyvan.track.Run`."""
        if not self.enabled or self._check_init_failed():
            return None
        if (cached := self.active_run) is not None:
            return cached
        with _INIT_LOCK:
            if self._check_init_failed():
                return None
            if (cached := self.run) is not None:
                if not getattr(cached, "finished", False):
                    return cached
                self.run = None
            if (eyvan_track := self._get_eyvan_track_module()) is None:
                return None
            try:
                kw, will_write, rank_num = self._prepare_start_kwargs(trainer=trainer, model=model, env_name=env_name)
                if will_write:
                    proj = str(kw.get("project") or "eyvan")
                    self._preflight_store_writable(kw.get("uri"), project=proj, org="default")
                run = eyvan_track.start(**kw)
            except Exception as exc:
                self._mark_init_failed()
                err = f"{type(exc).__name__}: {exc}"
                msg = f"Failed to initialize Eyvan tracking ({err}); disabling Eyvan tracking for this run."
                warnings.warn(msg, UserWarning, stacklevel=2)
                return None
            self.run = run
            self._owns_run = True
            self._register_finalizer(run)
            if rank_num == 0 and getattr(run, "active", True):
                rname = getattr(run, "name", kw.get("name"))
                rid = getattr(run, "id", None)
                self._log_active_banner(rname, rid, getattr(run, "store_root", None))
            return run

    def close(self, status: str = "finished") -> None:
        """Idempotently flush, finish, and clear the cached Eyvan tracking run."""
        with _INIT_LOCK:
            self._detach_finalizer()
            run = self.run
            self.run = None
        if self._owns_run:
            close_run(run, status=status)
        elif run is not None:
            with suppress(Exception):
                run.flush()

    def build_axes(
        self, metrics: _OptMap, *, mode: str = "train", axes: tp.Mapping[str, float | int] | None = None
    ) -> dict[str, float | int]:
        """Compute automatic ``wall_s`` and cumulative ``tokens`` axes merged with caller ``axes``."""
        if self.wall_start_t is None:
            self.wall_start_t = time.monotonic()
        tokens_seen = float(self.tokens_seen)
        saw = False
        if mode == "train" and isinstance(metrics, tp.Mapping):
            for op, cands in _TOKEN_AXIS_GROUPS:
                for key in cands:
                    if (v := metrics.get(key)) is not None and (r := to_scalar(v, read_array=self._read_array))[0]:
                        if math.isfinite(r[1]) and r[1] >= 0.0:
                            tokens_seen = max(tokens_seen, float(r[1])) if op == "max" else tokens_seen + float(r[1])
                            self.tokens_seen = tokens_seen
                            saw = True
                            break
                if saw:
                    break
        merged: dict[str, float | int] = {"wall_s": max(0.0, float(time.monotonic() - self.wall_start_t))}
        if saw or tokens_seen > 0.0:
            merged["tokens"] = tokens_seen
        if axes is not None:
            merged.update(axes)
        return merged

    def _sanitize_meta(self, mapping: _Map, *, drop_nonfinite: bool = False) -> dict[str, _Any]:
        out: dict[str, _Any] = {}
        for k, v in mapping.items():
            if v is not None:
                norm = normalize_meta_value(v, read_array=self._read_array)
                if not (drop_nonfinite and (norm is None or (isinstance(norm, float) and not math.isfinite(norm)))):
                    out[sanitize_key(k)] = norm
        return out

    def log_metrics(
        self,
        metrics: _Map,
        step: int,
        log_as: tp.Literal["summary", "config"] | None = None,
        *,
        axes: tp.Mapping[str, float | int] | None = None,
    ) -> None:
        """Log scalars, histograms, summaries/config, and rank-0 progress to Eyvan without raising."""
        run = self.ensure_run()
        should_report = self._should_report_progress(log_as)
        if run is None and not should_report:
            return
        if log_as in ("summary", "config"):
            if run is not None:
                try:
                    if san := self._sanitize_meta(metrics):
                        if log_as == "summary":
                            run.summary(**san)
                        else:
                            run.config(san)
                except Exception as exc:
                    warnings.warn(f"Failed to log {log_as} metrics to Eyvan: {exc}", stacklevel=2)
            return
        ra = self._read_array
        step_ok = type(step) is int and 0 <= step <= MAX_INT64
        step_int = step if step_ok else (self._nn(step, clamp=True, rnd=True) or 0)
        clean_axes = None if axes is None else sanitize_axes(axes, read_array=ra)
        fast = type(metrics) is dict and self._clean_keys.issuperset(metrics)
        if fast and _FLOAT_TYPE_SET.issuperset(map(type, metrics.values())):
            scalars: dict[str, float] = metrics
            hist_tuples: tp.Any = ()
            hist_arrays: tp.Any = ()
        else:
            scalars = {}
            skey_fn = _sanitize_str_key
            clean_keys = self._clean_keys
            hist_tuples = []
            hist_arrays = []
            for key, val in metrics.items():
                if val is None:
                    continue
                skey = skey_fn(key) if type(key) is str else sanitize_key(key)
                vt = type(val)
                if vt is float:
                    if type(key) is str and skey == key and len(clean_keys) < 4096:
                        clean_keys.add(key)
                    scalars[skey] = val
                elif vt is int or vt is bool:
                    scalars[skey] = float(val)
                else:
                    try:
                        is_sc, sval = to_scalar(val, read_array=ra)
                        if is_sc:
                            scalars[skey] = sval
                        elif run is not None:
                            is_sq = isinstance(val, list | tuple) or _is_arr(val)
                            is_pair = isinstance(val, tuple) and len(val) == 2
                            if is_pair and all(isinstance(x, list | tuple) or _is_arr(x) for x in val):
                                hist_tuples.append((skey, val[0], val[1]))
                            elif is_sq:
                                hist_arrays.append((skey, val))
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
            if hist_tuples or hist_arrays:
                ax_kw = {"axes": clean_axes} if clean_axes else {}
                fin = math.isfinite
                for skey, bc, be in hist_tuples:
                    try:
                        if (cf := _flat_floats(bc, ra)) and (ef := _flat_floats(be, ra)):
                            n = len(cf)
                            ok = 1 <= n <= MAX_HIST_BINS and len(ef) == n + 1 and all(fin(x) and x >= 0.0 for x in cf)
                            if ok and all(fin(x) for x in ef) and all(ef[i + 1] > ef[i] for i in range(n)):
                                run.histogram(skey, counts=[round(x) for x in cf], edges=ef, step=step_int, **ax_kw)
                            elif samples := histogram_tuple_to_samples(cf, ef):
                                run.histogram(skey, values=samples, step=step_int, **ax_kw)
                    except Exception as exc:
                        warnings.warn(f"Failed to log histogram {skey!r} to Eyvan: {exc}", stacklevel=2)
                for skey, rv in hist_arrays:
                    try:
                        if fl := _flat_floats(rv, ra):
                            run.histogram(skey, values=fl, step=step_int, **ax_kw)
                    except Exception as exc:
                        warnings.warn(f"Failed to log array histogram {skey!r} to Eyvan: {exc}", stacklevel=2)
        if should_report and self._is_rank_zero_for_progress() and callable(rfn := self._get_progress_reporter()):
            rt = self._resolve_progress_total_steps()
            tot = max(int(rt), step_int) if (rt is not None and _is_scalar_of(rt, (int,)) and int(rt) >= 0) else None
            try:
                rfn(step=step_int, total=tot, metrics={k: v for k, v in scalars.items() if math.isfinite(v)})
            except Exception as exc:
                warnings.warn(f"Failed to report progress to Eyvan: {exc}", stacklevel=2)

    def log_summary(self, payload: _Map) -> None:
        """Write sanitized summary key/value pairs to an already-active Eyvan run."""
        if (run := self.active_run if payload else None) is not None and hasattr(run, "summary"):
            try:
                if san := self._sanitize_meta(payload, drop_nonfinite=True):
                    run.summary(**san)
            except Exception as exc:
                logger.debug("Failed to record Eyvan summary metadata: %s", exc)

    def log_checkpoint(self, checkpoint_path: str, step: int, *, is_temporary: bool = False) -> None:
        """Record checkpoint save metadata onto the active Eyvan run summary."""
        if not checkpoint_path:
            return
        self.checkpoints_saved += 1
        data: dict[str, _Any] = {"last_checkpoint_path": str(checkpoint_path), "last_checkpoint_step": max(int(step), 0)}
        data["checkpoints_saved"] = self.checkpoints_saved
        if not is_temporary:
            data["checkpoint_path"] = str(checkpoint_path)
        self.log_summary(data)

    def _finite_scalars(self, mapping: _Map) -> dict[str, float]:
        ra = self._read_array
        out: dict[str, float] = {}
        for k, v in mapping.items():
            if v is not None and (r := to_scalar(v, read_array=ra))[0] and math.isfinite(r[1]):
                out[str(k)] = float(r[1])
        return out

    def log_eval_summary(self, eval_metrics: _Map) -> None:
        """Cache and forward finite scalar evaluation summary metrics to the active run."""
        if isinstance(eval_metrics, tp.Mapping) and (fin := self._finite_scalars(eval_metrics)):
            self.last_eval_summary_metrics = dict(fin)
            self.log_summary(fin)

    def log_final_summary(
        self,
        *,
        final_step: _Any = None,
        checkpoint_path: _OptStr = None,
        final_eval_metrics: _OptMap = None,
        stop_reason: _OptStr = None,
    ) -> None:
        """Record terminal step, checkpoint, throughput, and eval summary metadata before closing."""
        if self.active_run is None:
            return
        data: dict[str, _Any] = {}
        if final_step is not None and (r := to_scalar(final_step, read_array=self._read_array))[0]:
            if math.isfinite(r[1]):
                data["final_step"] = max(int(r[1]), 0)
        if isinstance(checkpoint_path, str) and (cp := checkpoint_path.strip()) not in {"", "SAVING_SKIPPED"}:
            data["checkpoint_path"] = cp
        if math.isfinite(self.tokens_seen) and self.tokens_seen > 0.0:
            data["total_tokens_seen"] = float(self.tokens_seen)
        if self.wall_start_t is not None:
            data["wall_time_s"] = max(0.0, float(time.monotonic() - self.wall_start_t))
        if isinstance(stop_reason, str) and (sr := stop_reason.strip()):
            data["stop_reason"] = sr
        if isinstance(ev := final_eval_metrics or self.last_eval_summary_metrics, tp.Mapping):
            data.update(self._finite_scalars(ev))
        if data:
            self.log_summary(data)

    def log_table(
        self,
        key: str,
        columns: tp.Sequence[str],
        rows: tp.Sequence[_Seq],
        *,
        step: int,
        stringify: tp.Callable[[_Any], str] = str,
    ) -> bool:
        """Record a bounded table snapshot on the active Eyvan run without raising."""
        if not rows or not columns or (run := self.ensure_run()) is None:
            return False
        cols = [str(c)[:MAX_KEY_LEN] for c in list(columns)[:TABLE_MAX_COLUMNS]]
        ra = self._read_array

        def _cell(c: _Any) -> _Any:
            if c is None or isinstance(c, bool | int | float | str):
                return c
            n = normalize_meta_value(c, read_array=ra) if _is_arr(c) else None
            return n if isinstance(n, bool | int | float | str) else stringify(c)

        bounded = [[_cell(c) for c in list(row)[: len(cols)]] for row in list(rows)[:TABLE_MAX_ROWS]]
        try:
            run.table(key, bounded, columns=cols, step=max(int(step), 0))
            return True
        except Exception as exc:
            logger.debug("Failed to log table %r to Eyvan: %s", key, exc)
            return False

    def log_completions(
        self,
        prompt: str,
        responses: tp.Sequence[str],
        *,
        rewards: _Any = None,
        advantages: _Any = None,
        group: str | int | None = None,
        answer: _OptStr = None,
        tokens: _Any = None,
        kl: _Any = None,
        truncated: _Any = None,
        policy_version: _OptInt = None,
        step: _OptInt = None,
    ) -> bool:
        """Record one LLM-RL completion group on the active Eyvan run without raising."""
        if (run := self._ready_run()) is None:
            return False
        ra = self._read_array
        try:
            if not (raw_resps := coerce_sequence(responses, read_array=ra)):
                return False
            resp_texts = [sanitize_utf8_text(item, MAX_TEXT_LEN) for item in raw_resps[:MAX_GROUP_SIZE]]
            sz = len(resp_texts)

            def _sz(vals: _Any, fn: tp.Callable[[_Any], _Any]) -> list[_Any] | None:
                s = None if vals is None else coerce_sequence(vals, read_array=ra)
                return [fn(v) for v in s[:sz]] if s is not None and len(s) >= sz else None

            def _tf(v: _Any) -> float:
                return r[1] if (r := to_scalar(v, read_array=ra))[0] else math.nan

            if isinstance(rewards, tp.Mapping):
                cre: _Any = {sanitize_key(n): c for n, vs in rewards.items() if (c := _sz(vs, _tf)) is not None} or None
            else:
                cre = _sz(rewards, _tf)

            def _tfin(v: _Any) -> float | None:
                return (
                    r[1] if (v is not None and (r := to_scalar(v, read_array=ra))[0] and math.isfinite(r[1])) else None
                )

            ans = sanitize_utf8_text(answer, MAX_TEXT_LEN) if answer is not None else None
            kw: dict[str, _Any] = {"rewards": cre, "advantages": _sz(advantages, _tf), "answer": ans}
            kw |= {"group": sanitize_text_label(group, MAX_LABEL_LEN), "kl": _sz(kl, _tfin)}
            kw |= {"tokens": _sz(tokens, lambda v: self._nn(v, clamp=True, rnd=True)), "truncated": _sz(truncated, bool)}
            kw |= {"policy_version": self._nn(policy_version), "step": self._nn(step, clamp=True)}
            run.completions(sanitize_utf8_text(prompt, MAX_TEXT_LEN), resp_texts, **kw)
            return True
        except Exception as exc:
            warnings.warn(f"Failed to log completions to Eyvan: {exc}", stacklevel=2)
            return False

    def log_episode(
        self,
        ret: _Any,
        length: _OptInt = None,
        *,
        success: bool | None = None,
        kind: str = "train",
        actor: str | int | None = None,
        env: _OptStr = None,
        seed: _OptInt = None,
        policy_version: _OptInt = None,
        learner_version: _OptInt = None,
        checkpoint: _OptStr = None,
        step: _OptInt = None,
        axes: _OptMap = None,
        extra: _OptMap = None,
    ) -> bool:
        """Record one completed RL episode on the active Eyvan run without raising."""
        if (run := self._ready_run(episodes=True)) is None:
            return False
        ra = self._read_array
        lbl = sanitize_text_label
        try:
            ok_ret, ret_val = to_scalar(ret, read_array=ra)
            if not ok_ret:
                return False
            suc = None if success is None else bool(success)
            knd = kind if kind in EPISODE_KINDS else "train"
            sd = coerce_int(seed, minimum=MIN_INT64, maximum=MAX_INT64, read_array=ra)
            kw: dict[str, _Any] = {"success": suc, "kind": knd, "actor": lbl(actor, MAX_ACTOR_LEN)}
            kw |= {"env": lbl(env, MAX_ENV_LEN), "seed": sd, "checkpoint": lbl(checkpoint, MAX_CHECKPOINT_LEN)}
            kw |= {"policy_version": self._nn(policy_version), "learner_version": self._nn(learner_version)}
            kw |= {"step": self._nn(step, clamp=True), "axes": sanitize_axes(axes, read_array=ra)}
            kw["extra"] = sanitize_extra(extra, read_array=ra)
            run.episode(ret_val, self._nn(length, clamp=True, rnd=True), **kw)
            return True
        except Exception as exc:
            warnings.warn(f"Failed to log episode to Eyvan: {exc}", stacklevel=2)
            return False

    def log_episodes(
        self,
        episodes: tp.Sequence[TrackedEpisode | _Map],
        *,
        kind: str = "train",
        env: _OptStr = None,
        policy_version: _OptInt = None,
        learner_version: _OptInt = None,
        step: _OptInt = None,
        axes: _OptMap = None,
    ) -> int:
        """Record a batch of episodes (either :class:`TrackedEpisode` objects or dicts)."""
        if not episodes or not self.enabled:
            return 0
        base: dict[str, _Any] = {"kind": kind, "env": env, "policy_version": policy_version}
        base |= {"learner_version": learner_version, "step": step, "axes": axes}
        count = 0
        for item in episodes:
            if isinstance(item, TrackedEpisode):
                rew = float(item.reward)
                ln = len(item.turns) if item.num_steps is None else int(item.num_steps)
                ok = bool(math.isfinite(rew) and rew > 0.0) if item.success is None else bool(item.success)
                ret = item.reward
                kw = {**base, "success": ok, "env": item.env or env, "extra": item.extra}
            elif isinstance(item, tp.Mapping):
                ret = item.get("ret", item.get("reward", 0.0))
                ln = item.get("length")
                kw = {**base, "kind": str(item.get("kind", kind)), **{k: item[k] for k in _EP_KEYS if k in item}}
            else:
                continue
            count += int(bool(self._emit_episode(ret, ln, **kw)))
        return count

    def log_rollout(
        self,
        steps: _Any = None,
        *,
        tracks: _OptMap = None,
        actions: _Any = None,
        action_names: _Any = None,
        every: int = 1,
        episode_id: str | int | None = None,
        actor: str | int | None = None,
        env: _OptStr = None,
        kind: str = "train",
        policy_version: _OptInt = None,
        step: _OptInt = None,
        axes: _OptMap = None,
    ) -> bool:
        """Record a sampled RL trajectory on the active Eyvan run without raising."""
        if (run := self._ready_run(episodes=True)) is None:
            return False
        ra = self._read_array
        lbl = sanitize_text_label
        try:
            r_tracks: dict[str, list[_Any]] = {}
            r_acts: list[_Any] | None = None

            def _add_track(k: _Any, seq: list[_Any]) -> None:
                if (sk := sanitize_key(k)) in r_tracks or len(r_tracks) < MAX_TRACKS:
                    r_tracks[sk] = seq[:MAX_ROLLOUT_STEPS]

            if steps is not None:
                if not (rows := coerce_sequence(steps, read_array=ra)):
                    return False
                rows = rows[:MAX_ROLLOUT_STEPS]
                if not all(isinstance(r, tp.Mapping) for r in rows):
                    return False
                for k in dict.fromkeys(k for r in rows for k in r if k != "action"):
                    _add_track(k, [r.get(k) for r in rows])
                if actions is None and any("action" in r for r in rows):
                    r_acts = [r.get("action") for r in rows]
            if isinstance(tracks, tp.Mapping):
                for k, vs in tracks.items():
                    if sq := coerce_sequence(vs, read_array=ra):
                        _add_track(k, sq)
            if actions is not None and (sq := coerce_sequence(actions, read_array=ra)):
                r_acts = sq[:MAX_ROLLOUT_STEPS]
            lens = [len(v) for v in r_tracks.values()] + ([len(r_acts)] if r_acts is not None else [])
            if not lens or (clen := min(min(lens), MAX_ROLLOUT_STEPS)) < 1:
                return False
            c_tracks: dict[str, list[float | None]] = {}
            for sk, vs in r_tracks.items():
                enc: list[float | None] = []
                for v in vs[:clen]:
                    if v is None:
                        enc.append(None)
                    elif (ok_f := to_scalar(v, read_array=ra))[0]:
                        enc.append(ok_f[1])
                    else:
                        break
                else:
                    c_tracks[sk] = enc
            r_names = coerce_sequence(action_names, read_array=ra) if action_names is not None else None
            c_act, c_names = (
                normalize_rollout_actions(r_acts[:clen], r_names, read_array=ra)
                if r_acts is not None
                else (None, _clean_action_names(r_names) if r_names is not None else None)
            )
            if not c_tracks and c_act is None:
                return False
            ev = coerce_int(every, minimum=1, clamp_min=True, read_array=ra) or 1
            kw: dict[str, _Any] = {"tracks": c_tracks or None, "actions": c_act, "action_names": c_names, "every": ev}
            kw |= {"episode_id": lbl(episode_id, MAX_LABEL_LEN), "actor": lbl(actor, MAX_ACTOR_LEN)}
            kw |= {"env": lbl(env, MAX_ENV_LEN), "kind": kind if kind in EPISODE_KINDS else "train"}
            kw |= {"policy_version": self._nn(policy_version), "step": self._nn(step, clamp=True)}
            kw["axes"] = sanitize_axes(axes, read_array=ra)
            return bool(run.rollout(**kw))
        except Exception as exc:
            warnings.warn(f"Failed to log rollout to Eyvan: {exc}", stacklevel=2)
            return False

    def log_histogram(
        self, key: str, values: _Any, *, step: _OptInt = None, bins: int = 64, axes: _OptMap = None
    ) -> bool:
        """Record a numeric distribution histogram on the active Eyvan run without raising."""
        if values is None or (run := self._ready_run()) is None:
            return False
        ra = self._read_array
        try:
            if not (flat := _flat_floats(values, ra)):
                return False
            ax = sanitize_axes(axes, read_array=ra)
            cb = coerce_int(bins, minimum=1, maximum=MAX_HIST_BINS, clamp_min=True, read_array=ra) or 64
            st = self._nn(step, clamp=True)
            run.histogram(sanitize_key(key), values=flat, step=st, bins=cb, **({"axes": ax} if ax else {}))
            return True
        except Exception as exc:
            warnings.warn(f"Failed to log histogram {key!r} to Eyvan: {exc}", stacklevel=2)
            return False

    def log_distributions(
        self, distributions: _Map, *, step: _OptInt = None, bins: int = 64, axes: _OptMap = None
    ) -> int:
        """Record multiple numeric distributions as Eyvan histograms in one call."""
        if not distributions or not self.enabled:
            return 0
        fn = self._emit_histogram
        return sum(bool(fn(k, v, step=step, bins=bins, axes=axes)) for k, v in distributions.items() if v is not None)

    def _emit_episode(self, ret: _Any, length: _OptInt = None, **kw: _Any) -> bool:
        return self.log_episode(ret, length, **kw)

    def _emit_rollout(self, steps: _Any = None, **kw: _Any) -> bool:
        return self.log_rollout(steps, **kw)

    def _emit_completions(self, prompt: str, responses: tp.Sequence[str], **kw: _Any) -> bool:
        return self.log_completions(prompt, responses, **kw)

    def _emit_histogram(self, key: str, values: _Any, **kw: _Any) -> bool:
        return self.log_histogram(key, values, **kw)

    def _finish_rl_distributions(
        self, dists: dict[str, _Any], icepop: _Any, extra: _OptMap, step: int, axes: _OptMap = None
    ) -> None:
        if icepop is not None and (is_vals := _flat_floats(icepop, self._read_array)):
            dists["rl/icepop_ratio_dist"] = is_vals
        if extra:
            dists.update(extra)
        self.log_distributions(dists, step=step, axes=axes)

    def log_rl_batch(
        self,
        *,
        step: int,
        prompts: _Seq,
        completions: _Seq,
        rewards: _Any,
        advantages: _Any,
        completion_mask: _Any,
        rewards_per_func: _Any = None,
        reward_func_names: tp.Sequence[str] = (),
        reward_weights: _Any = None,
        completion_lengths: _Any = None,
        ref_per_token_logps: _Any = None,
        old_per_token_logps: _Any = None,
        rollout_logps: _Any = None,
        kl: _Any = None,
        kl_estimator: str = "k3",
        values: _Any = None,
        truncated_flags: tp.Sequence[bool] = (),
        generation_factor: int = 1,
        has_environment_feedback: bool = False,
        active_is_ratios: _Any = None,
        policy_version: _OptInt = None,
        max_groups: int = MAX_COMPLETION_GROUPS_PER_STEP,
        reward_dist_key: str = "rl/reward_dist",
        extra_distributions: _OptMap = None,
        stringify: tp.Callable[[_Any], str] = str,
    ) -> None:
        """Log single-turn RL completion groups and distributions (GRPO, GSPO, PPO, RLOO)."""
        if not self.enabled:
            return
        ra = self._read_array
        try:
            cur_step = max(0, int(step))
            pv = cur_step if policy_version is None else max(0, int(policy_version))
            rew_l = _flat_floats(rewards, ra)
            adv_m = _float_matrix(advantages, ra)
            mask_m = _float_matrix(completion_mask, ra)
            if rew_l is None or adv_m is None or mask_m is None:
                return
            m_rows, m_sh = mask_m
            if len(m_sh) == 1:
                row0 = m_rows[0]
                m_rows = [[m] for m in row0]
                m_sh = (len(row0), 1)
            clen = _flat_floats(completion_lengths, ra) if completion_lengths is not None else None
            clen = clen if clen is not None and len(clen) == m_sh[0] else [sum(row) for row in m_rows]
            denoms = [max(sum(row), 1.0) for row in m_rows]
            seq_adv, active_adv = _masked_series(adv_m, m_rows, m_sh, denoms)
            p_kl = a_kl = None
            if kl is not None and (kl_m := _float_matrix(kl, ra)) is not None:
                p_kl, a_kl = _masked_series(kl_m, m_rows, m_sh, denoms)
            elif kl is None and ref_per_token_logps is not None:
                pol = old_per_token_logps if old_per_token_logps is not None else rollout_logps
                if pol is not None:
                    if kl_l := compute_per_episode_kl(pol, ref_per_token_logps, m_rows, kl_estimator, read_array=ra):
                        p_kl = a_kl = [math.nan if v is None else float(v) for v in kl_l]
            pf_m = _float_matrix(rewards_per_func, ra) if rewards_per_func is not None else None
            pf_rows = pf_m[0] if (pf_m is not None and len(pf_m[1]) == 2) else None
            nc = pf_m[1][1] if pf_rows is not None else 0
            names_in = [*reward_func_names, "environment"] if has_environment_feedback else list(reward_func_names)
            rnames: list[str] = []
            for i in range(nc):
                base = names_in[i] if i < len(names_in) else f"reward_{i}"
                rnames.append(f"{base}_{i}" if base in rnames else base)
            rw = _flat_floats(reward_weights, ra) if (nc > 0 and reward_weights is not None) else None
            if rw and has_environment_feedback and len(rw) == nc - 1:
                rw = [*rw, 1.0]
            wl = (rw if rw and len(rw) == nc else [1.0] * nc) if nc > 0 else None
            gsz = max(int(generation_factor), 1)
            clist = list(completions)
            plist = list(prompts)
            for gi in range(min(min(len(rew_l), len(clist)) // gsz, max(int(max_groups), 0))):
                st = gi * gsz
                en = (gi + 1) * gsz
                rp = plist[st] if st < len(plist) else (plist[gi] if gi < len(plist) else "")
                pf_sl = pf_rows[st:en] if pf_rows and nc else None
                rew_a = align_weighted_reward_components(rew_l[st:en], pf_sl, rnames, wl)
                kw: dict[str, _Any] = {"rewards": rew_a, "advantages": seq_adv[st:en], "group": f"s{cur_step}-g{gi}"}
                kw |= {"tokens": clen[st:en], "kl": p_kl[st:en] if p_kl is not None else None, "policy_version": pv}
                kw |= {
                    "step": cur_step,
                    "truncated": list(truncated_flags[st:en]) if len(truncated_flags) >= en else None,
                }
                self._emit_completions(stringify(rp) or "<prompt>", [stringify(x) for x in clist[st:en]], **kw)
            dists: dict[str, _Any] = {reward_dist_key: rew_l, "rl/advantage_dist": active_adv}
            dists["rl/completion_length_dist"] = clen
            if a_kl is not None:
                dists["rl/kl_dist"] = a_kl
            if values is not None and (vm := _float_matrix(values, ra)) is not None:
                _, dists["rl/value_dist"] = _masked_series(vm, m_rows, m_sh, denoms)
            self._finish_rl_distributions(dists, active_is_ratios, extra_distributions, cur_step)
        except Exception as exc:
            logger.warning("Eyvan RL batch logging failed (%s): %s", type(exc).__name__, exc)

    def log_agentic_episodes(
        self,
        episodes: tp.Sequence[TrackedEpisode],
        *,
        step: int,
        is_train: bool = True,
        env_name: _OptStr = None,
        policy_version: _OptInt = None,
        advantages: _Any = None,
        comp_mask: _Any = None,
        policy_logps: _Any = None,
        ref_logps: _Any = None,
        kl_estimator: _OptStr = None,
        reward_dist_values: _Any = None,
        length_dist_key: str = "rl/action_tokens_dist",
        icepop_active_ratios: _Any = None,
        max_rollouts: int = MAX_ROLLOUTS_PER_STEP,
        max_completion_groups: int = MAX_COMPLETION_GROUPS_PER_STEP,
        extra_distributions: _OptMap = None,
    ) -> None:
        """Log multi-turn / agentic RL episodes, sampled rollouts, grouped completions, and distributions."""
        if not episodes:
            return
        sc = [max(0, len(ep.turns) if ep.num_steps is None else int(ep.num_steps)) for ep in episodes]
        at = [max(0, int(ep.action_tokens)) for ep in episodes]
        tb = int(self.total_turns)
        ab = int(self.total_action_tokens)
        if not self.enabled:
            if is_train:
                self.total_turns = tb + sum(sc)
                self.total_action_tokens = ab + sum(at)
            return
        ra = self._read_array
        try:
            cur_step = max(0, int(step))
            kind = "train" if is_train else "eval"
            pv = cur_step if policy_version is None else max(0, int(policy_version))
            denv = (env_name or "agent").strip()[:MAX_ENV_LEN]
            mm = _float_matrix(comp_mask, ra) if comp_mask is not None else None
            am = _float_matrix(advantages, ra) if advantages is not None else None
            if am is None:
                ep_adv = adv_h = [0.0] * len(episodes)
            elif mm is not None and len(am[1]) == 2 and am[1] == mm[1]:
                ep_adv, adv_h = _masked_series(am, mm[0], mm[1], finite_only=True)
                ep_adv = ep_adv[: len(episodes)]
            else:
                ep_adv = adv_h = [v for row in am[0] for v in row][: len(episodes)]
            ct = tb
            ca = ab
            for i, ep in enumerate(episodes):
                if is_train:
                    ct = ct + sc[i]
                    ca = ca + at[i]
                rew = float(ep.reward)
                eenv = (ep.env or denv).strip()[:MAX_ENV_LEN] or denv
                ok = bool(math.isfinite(rew) and rew > 0.0) if ep.success is None else bool(ep.success)
                kw_e = {"success": ok, "kind": kind, "env": eenv, "policy_version": pv, "learner_version": cur_step}
                kw_e |= {"step": cur_step, "axes": {"env_turns": float(ct), "action_tokens": float(ca)}}
                kw_e["extra"] = ep.extra
                self._emit_episode(rew, sc[i], **kw_e)
            if is_train:
                self.total_turns = ct
                self.total_action_tokens = ca
            b_ax = {"env_turns": float(ct), "action_tokens": float(ca)}
            elig = [i for i, ep in enumerate(episodes) if ep.turns]
            for i in select_rollout_sample_indices([float(ep.reward) for ep in episodes], elig, cap=max_rollouts):
                if not (turns := (ep := episodes[i]).turns[:MAX_ROLLOUT_STEPS]):
                    continue
                tr: dict[str, list[float | None]] = {
                    k: [float(getattr(t, k)) for t in turns]
                    for k in ("reward", "action_tokens", "terminated", "truncated")
                }
                if any(t.obs_tokens is not None for t in turns):
                    tr["obs_tokens"] = [0.0 if t.obs_tokens is None else float(t.obs_tokens) for t in turns]
                if any(t.mean_logprob is not None for t in turns):
                    tr["mean_logprob"] = [t.mean_logprob for t in turns]
                a_ids, a_names = encode_action_labels([t.action_text for t in turns])
                eenv = (ep.env or denv).strip()[:MAX_ENV_LEN] or denv
                kw_r: dict[str, _Any] = {"tracks": tr, "actions": a_ids, "action_names": a_names, "env": eenv}
                kw_r |= {"kind": kind, "episode_id": ep.episode_id or f"s{cur_step}-e{i}", "policy_version": pv}
                kw_r |= {"step": cur_step, "axes": b_ax}
                self._emit_rollout(**kw_r)
            p_kl = None
            if ref_logps is not None and policy_logps is not None and mm is not None:
                est = self._resolve_kl_estimator(kl_estimator)
                comp = compute_per_episode_kl(policy_logps, ref_logps, mm[0], est, read_array=ra)
                p_kl = comp if len(comp) == len(episodes) else None
            grouped: dict[str | int, list[int]] = {}
            for i, ep in enumerate(episodes):
                grouped.setdefault(ep.group_key, []).append(i)
            pref = f"s{cur_step}" if is_train else f"eval-s{cur_step}"
            for gk, gi in list(grouped.items())[: max(0, int(max_completion_groups))]:
                if not (gi := gi[:MAX_GROUP_SIZE]):
                    continue
                if all(episodes[i].reward_components for i in gi):
                    cks = list(dict.fromkeys(ck for i in gi for ck in (episodes[i].reward_components or ())))
                    grew: _Any = {}
                    for ck in cks:
                        grew[sanitize_key(ck)] = [float((episodes[i].reward_components or {}).get(ck, 0.0)) for i in gi]
                else:
                    grew = [float(episodes[i].reward) for i in gi]
                gl = str(gk)
                kl_a = [p_kl[i] for i in gi] if p_kl is not None and any(p_kl[i] is not None for i in gi) else None
                advs = [float(ep_adv[i]) if i < len(ep_adv) else 0.0 for i in gi]
                grp = f"{pref}-{gl if gl.startswith(('p', 'g')) else f'g{gl}'}"
                kw_c: dict[str, _Any] = {"rewards": grew, "advantages": advs, "group": grp}
                kw_c |= {"tokens": [at[i] for i in gi], "kl": kl_a, "policy_version": pv, "step": cur_step}
                kw_c["truncated"] = [bool(episodes[i].truncated) for i in gi]
                resps = [clip_text(episodes[i].response_text, MAX_TEXT_LEN) for i in gi]
                self._emit_completions(episodes[gi[0]].prompt_text, resps, **kw_c)
            rd = reward_dist_values if reward_dist_values is not None else [float(ep.reward) for ep in episodes]
            dists: dict[str, _Any] = {"rl/reward_dist": rd, "rl/advantage_dist": adv_h}
            dists["rl/episode_turns_dist"] = [float(c) for c in sc]
            dists[length_dist_key] = [float(c) for c in at]
            self._finish_rl_distributions(dists, icepop_active_ratios, extra_distributions, cur_step, b_ax)
        except Exception as exc:
            logger.warning("Eyvan agentic telemetry logging failed (%s): %s", type(exc).__name__, exc)
