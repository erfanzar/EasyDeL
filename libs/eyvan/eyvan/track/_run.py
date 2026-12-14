# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""In-job run-tracking client behind :mod:`eyvan.track`."""

from __future__ import annotations

import atexit
import getpass
import json
import math
import os
import random
import re
import secrets
import socket
import sys
import threading
import time
import typing as tp
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from eyvan.track import _format as fmt
from eyvan.track import _rich
from eyvan.track._format import ensure
from eyvan.track._store import (
    TrackingStore,
    TrackingStoreError,
    collect_known_store_roots,
    scope_tracking_uri,
    store_for_uri,
)

VALID_VISIBILITIES: tuple[str, ...] = ("private", "shared", "team")
DEFAULT_LOCAL_STORE = "~/.eyvan/tracking"
DEFAULT_SPILL_DIR = "~/.eyvan/tracking-spill"
DEFAULT_ORG = "default"

_KEY = _rich._KEY
_SLUG_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_PREFIX_UNSAFE = re.compile(r"[^a-z0-9-]+")
_COLLAPSE_DASH = re.compile(r"-{2,}")
_MAX_NAME = 256
_MAX_TAGS = 64
_MAX_JSON_DEPTH = 32
_STATS_INTERVAL_S = 60.0
_HEARTBEAT_INTERVAL_S = 120.0
_DEFAULT_FINISH_TIMEOUT_S = 30.0
_MAX_EXTRA = 32
_MAX_ACTOR = 64
_MAX_ENV = 128
_MAX_CHECKPOINT = 256
_FLOAT_TYPE_SET = frozenset((float,))

_ADJECTIVES = tuple(
    "agate alpine amber astral azure bold bright brisk bronze calm cedar cinder clear cobalt copper coral "
    "crimson crisp dawn deft drift ember emerald faint fern flint frost gilded glacial golden granite harbor "
    "ivory jade keen lively lucid lunar marble meadow misty nimble noble ochre olive opal pebble pine placid "
    "polar quartz quiet radiant rapid river ruby russet saffron sage scarlet serene silver slate solar steady "
    "still stone stormy sunny swift teal timber topaz velvet verdant vivid warm wild willow zenith".split()
)
_NOUNS = tuple(
    "albatross anchor antelope aurora badger beacon bison breeze brook canyon caribou cascade chamois citadel "
    "comet compass condor coyote crane crest cypress dolphin dune eagle eclipse falcon fjord fox gazelle gecko "
    "glacier grove harrier hawk heron horizon ibex island jaguar kestrel lagoon lantern lark leopard lynx "
    "marmot merlin mesa meteor nebula newt orca oriole osprey otter owl panther peak pelican peregrine phoenix "
    "pika plover puma quail rapids raven reef ridge robin salmon sequoia sparrow spire starling summit swift "
    "tern thistle tiger tundra valley vortex walrus wren zephyr".split()
)

_OptStr = str | None
_OptInt = int | None
_OptMap = tp.Mapping[str, object] | None
_Spilled = tuple[Path, Path, str, int]
Clock: tp.TypeAlias = tp.Callable[[], float]


def generate_run_name(*, prefix: _OptStr = None, seed: _OptInt = None) -> str:
    """Generate a readable W&B-style run name such as ``amber-falcon-42``."""
    ensure(prefix is None or isinstance(prefix, str), "prefix must be a string or None", TypeError)
    ensure(seed is None or (not isinstance(seed, bool) and isinstance(seed, int)), "seed must be int or None", TypeError)
    if seed is None:
        a = _ADJECTIVES[secrets.randbelow(len(_ADJECTIVES))]
        n = _NOUNS[secrets.randbelow(len(_NOUNS))]
        num = secrets.randbelow(99) + 1
    else:
        rng = random.Random(seed)
        a = rng.choice(_ADJECTIVES)
        n = rng.choice(_NOUNS)
        num = rng.randint(1, 99)
    base = f"{a}-{n}-{num}"
    if prefix is None:
        return base
    low = prefix.strip().lower().replace("_", "-").replace("/", "-").replace(".", "-")
    clean = _COLLAPSE_DASH.sub("-", _PREFIX_UNSAFE.sub("-", low)).strip("-")
    budget = 64 - len(base) - 1
    trimmed = clean[:budget].rstrip("-") if clean and budget >= 1 else ""
    return f"{trimmed}-{base}" if trimmed else base


class _UnavailableTrackingStore:
    def __init__(self, root: str, reason: str) -> None:
        self.root = root
        self._reason = reason

    def _fail(self, *_a: object, **_kw: object) -> tp.NoReturn:
        raise TrackingStoreError(f"tracking store {self.root!r} is unavailable: {self._reason}")

    put = get = list = _fail  # type: ignore[assignment]


@dataclass(frozen=True, slots=True)
class TrackLimits:
    """Per-run bounds that keep user code from growing tracking without limit."""

    max_keys: int = 2000
    max_records_per_s: int = 500
    max_queued: int = 50_000
    batch_records: int = 1000
    max_hist_keys: int = 256
    max_episodes_per_s: int = 2000
    max_media_keys: int = 256
    max_blob_bytes: int = 1024 * 1024 * 1024

    def __post_init__(self) -> None:
        for nm in self.__slots__:
            v = getattr(self, nm)
            ensure(not isinstance(v, bool) and isinstance(v, int) and v >= 1, f"{nm} must be a positive integer")


@dataclass(frozen=True, slots=True)
class ReplayResult:
    """Outcome of :func:`replay_spill`."""

    replayed: int
    failed: int
    errors: tuple[str, ...] = ()


@dataclass(slots=True)
class _Upload:
    key: str
    data: bytes | None
    records: int
    blob: bool = False
    done: bool = False
    retained: bool = False
    raw_records: list[dict[str, object]] | None = None

    def ensure_bytes(self) -> bytes:
        if self.data is None:
            self.data = fmt.encode_segment(self.raw_records or ())
            self.raw_records = None
        return self.data


@dataclass(slots=True)
class _UploadBatch:
    payloads: list[_Upload]
    final: bool = False
    done: threading.Event = field(default_factory=threading.Event)
    clean: bool = True
    expired: bool = False
    terminal: _OptStr = None
    finalized: bool = False
    wait_for: tuple[_UploadBatch, ...] = ()
    retain_lock: tp.Any = field(default_factory=threading.Lock)


def _check_step(step: _OptInt) -> None:
    ensure(step is None or (not isinstance(step, bool) and isinstance(step, int) and step >= 0), "step must be >= 0")


def _jsonable(value: object, depth: int = 0) -> object:
    if depth > _MAX_JSON_DEPTH:
        return repr(value)[:1000]
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return fmt.encode_value(value)
    if isinstance(value, tp.Mapping):
        return {str(k): _jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_jsonable(item, depth + 1) for item in value]
    if callable(item := getattr(value, "item", None)):
        with suppress(Exception):
            return _jsonable(item(), depth + 1)
    return repr(value)[:1000]


def _env_int(env: tp.Mapping[str, str], names: tuple[str, ...], default: int, ceiling: int) -> int:
    for n in names:
        if (raw := env.get(n)) is not None:
            with suppress(ValueError):
                if 0 <= (val := int(raw)) <= ceiling:
                    return val
    return default


_UNCAUGHT = _HOOK_INSTALLED = False
_HOOK_LOCK = threading.Lock()


def _install_excepthook() -> None:
    global _HOOK_INSTALLED
    with _HOOK_LOCK:
        if _HOOK_INSTALLED:
            return
        prev = sys.excepthook

        def hook(exc_type: type[BaseException], exc: BaseException, tb: tp.Any) -> None:
            global _UNCAUGHT
            _UNCAUGHT = True
            prev(exc_type, exc, tb)

        sys.excepthook = hook
        _HOOK_INSTALLED = True


class Run:
    """One tracked run as seen by this process (one attempt of one rank)."""

    def __init__(self, spec: dict[str, tp.Any]) -> None:
        self.id = spec["run_id"]
        self.name = spec["name"]
        self.group = spec["group"]
        self.tags = spec["tags"]
        self.attempt = spec["attempt"]
        self.rank = spec["rank"]
        self.workload_id = spec["workload_id"]
        self.owner = spec["owner"]
        self.visibility = spec["visibility"]
        self.experiment = spec["experiment"]
        self.active = spec["active"]
        self.episodes_active = spec["episodes_active"]
        self._store = spec["store"]
        self._spill_dir = spec["spill_dir"]
        self._limits = spec["limits"]
        self._flush_interval_s = spec["flush_interval_s"]
        self._clock = spec["clock"]
        self._writer = secrets.token_hex(6)
        self._lock = threading.Lock()
        self._spill_lock = threading.Lock()
        self._batches: deque[_UploadBatch] = deque()
        self._inflight: list[_UploadBatch] = []
        self._blob_queue = []
        self._spill_backlog = []
        self._upload_pending = self._pending = self._next_step = self._records = self._spilled = self._seq = 0
        self._rollout_calls = self._completion_groups = self._blob_total = 0
        self._buffers: dict[str, list[dict[str, object]]] = {s: [] for s in fmt.STREAMS}
        self._keys = set()
        self._valid_keys = set()
        self._hist_keys = set()
        self._table_keys = set()
        self._media_keys = set()
        self._blob_shas = set()
        self._valid_key_cap = max(self._limits.max_keys, 4096)
        self._rates = {}
        self._config = {}
        self._rate_second = -1
        self._rate_count = 0
        self._dropped = {"keys": 0, "rate": 0, "invalid": 0, "queue": 0}
        self._stats_dirty = False
        self._last_stats = self._clock()
        self._finished = False
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = None
        if not (self.active or self.episodes_active):
            return
        if self.active:
            host = "unknown"
            with suppress(OSError):
                host = socket.gethostname()
            rec: dict[str, object] = {"op": fmt.META_START, "t": self._clock(), "fmt": fmt.FORMAT_VERSION}
            rec.update(name=self.name, group=self.group, tags=list(self.tags), workload_id=self.workload_id)
            rec.update(attempt=self.attempt, rank=self.rank, host=host, pid=os.getpid())
            rec.update({k: v for k in ("owner", "visibility", "experiment") if (v := getattr(self, k)) is not None})
            self._buffers[fmt.STREAM_META].append(rec)
            self._pending = 1
        _install_excepthook()
        atexit.register(self._at_exit)
        self._thread = threading.Thread(target=self._loop, name=f"eyvan-track-{self.id}", daemon=True)
        self._thread.start()

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def store_root(self) -> str:
        return self._store.root

    def _validate_name(self, key: object, what: str) -> str:
        if type(key) is str and key in self._valid_keys:
            return key
        valid = _rich.check_name(key, what)
        if len(self._valid_keys) < self._valid_key_cap:
            self._valid_keys.add(valid)
        return valid

    def _validate_axes(self, axes: _OptMap) -> tuple[dict[str, float], int]:
        if axes is None or (type(axes) is dict and not axes):
            return {}, 0
        vk = self._valid_keys
        isf = math.isfinite
        if type(axes) is dict:
            if len(axes) == 1:
                ax, raw = next(iter(axes.items()))
                if type(ax) is str and ax in vk:
                    if type(raw) is int:
                        return {ax: float(raw)}, 0
                    if type(raw) is float:
                        return ({ax: raw}, 0) if isf(raw) else ({}, 1)
            elif (
                vk.issuperset(axes) and _FLOAT_TYPE_SET.issuperset(map(type, axes.values())) and isf(sum(axes.values()))
            ):
                return axes.copy(), 0
        else:
            ensure(isinstance(axes, tp.Mapping), "axes must be a mapping of axis names to numbers", TypeError)
        kept = {}
        inv = 0
        for ax, raw in axes.items():
            self._validate_name(ax, "axis name")
            if isf(fv := _rich.number(ax, raw)):
                kept[ax] = fv
            else:
                inv += 1
        return kept, inv

    def log(self, values: tp.Mapping[str, object], step: _OptInt = None, *, axes: _OptMap = None) -> None:
        """Record scalar values at ``step``."""
        if self._finished:
            return
        if step is not None and (type(step) is not int or step < 0):
            _check_step(step)
        vk = self._valid_keys
        isf = math.isfinite
        if (
            type(values) is dict
            and vk.issuperset(values)
            and _FLOAT_TYPE_SET.issuperset(map(type, values.values()))
            and isf(sum(values.values()))
        ):
            encoded: dict[str, float | str] = values.copy()
        else:
            ensure(type(values) is dict or isinstance(values, tp.Mapping), "values must be a mapping", TypeError)
            isnan = math.isnan
            encoded = {}
            for key, val in values.items():
                self._validate_name(key, "metric key")
                vt = type(val)
                if vt is float:
                    encoded[key] = val if isf(val) else ("nan" if isnan(val) else ("inf" if val > 0 else "-inf"))
                elif vt is int:
                    encoded[key] = float(val)
                else:
                    encoded[key] = fmt.encode_value(_rich.number(key, val))
        x, inv_x = self._validate_axes(axes) if axes is not None else ({}, 0)
        if not self.active or self._finished:
            return
        flush_now = False
        with self._lock:
            if self._finished:
                return
            self._stats_dirty = True
            if inv_x:
                self._dropped["invalid"] += inv_x
            now = self._clock()
            step = self._next_step if step is None else step
            if step >= self._next_step:
                self._next_step = step + 1
            if (sec := int(now)) != self._rate_second:
                self._rate_second = sec
                self._rate_count = 0
            if self._rate_count >= self._limits.max_records_per_s:
                self._dropped["rate"] += 1
                return
            self._rate_count += 1
            keys = self._keys
            if keys.issuperset(encoded):
                kept = encoded
            else:
                kept = {}
                max_k = self._limits.max_keys
                for k, v in encoded.items():
                    if k not in keys:
                        if len(keys) >= max_k:
                            self._dropped["keys"] += 1
                            continue
                        keys.add(k)
                    kept[k] = v
            if not kept or not self._queue_ok_locked():
                return
            buf = self._buffers[fmt.STREAM_SCALARS]
            buf.append({"step": step, "t": now, "v": kept, "x": x} if x else {"step": step, "t": now, "v": kept})
            self._pending += 1
            self._records += 1
            flush_now = len(buf) >= self._limits.batch_records and not self._wake.is_set()
        if flush_now:
            self._wake.set()

    def _submit(
        self, stream: str, rname: str, payload: dict[str, object], step: _OptInt, active: bool, **opt: tp.Any
    ) -> tp.Any:
        media = opt.get("media")
        bfield = opt.get("blob_field", "blob")
        aid = opt.get("auto_id")
        if not active or self._finished:
            return None
        lim = opt.get("rate_limit") or self._limits.max_records_per_s
        with self._lock:
            if self._finished:
                return None
            self._stats_dirty = True
            if inv := opt.get("invalid", 0):
                self._dropped["invalid"] += inv
            cnt = 0
            if aid is not None and aid[0] == "_rollout_calls":
                cnt = self._rollout_calls = self._rollout_calls + 1
                if (cnt - 1) % opt.get("every", 1):
                    return None
            now = self._clock()
            sec = int(now)
            win, used = self._rates.get(rname, (-1, 0))
            win, used = (sec, 0) if sec != win else (win, used)
            if used >= lim:
                self._dropped["rate"] += 1
                return None
            self._rates[rname] = (win, used + 1)
            if (kg := opt.get("key_gate")) is not None:
                kset, kn, kl = kg
                if kn not in kset:
                    if len(kset) >= kl:
                        self._dropped["keys"] += 1
                        return None
                    kset.add(kn)
            if (media is not None or bfield == "video") and not self._queue_ok_locked():
                return None
            if media is not None:
                if (ref := self._enqueue_blob_locked(*media)) is None:
                    return None
                payload[bfield] = ref
            else:
                ref = None
                if bfield == "video":
                    payload[bfield] = None
            if aid is not None:
                if aid[0] != "_rollout_calls":
                    setattr(self, aid[0], cnt := getattr(self, aid[0]) + 1)
                payload[aid[1]] = aid[2] or f"{aid[3]}{self.attempt}-{self.rank}-{cnt}"
            st = (
                (
                    max(self._next_step - 1, 0)
                    if opt.get("default_zero")
                    else (self._next_step - 1 if self._next_step > 0 else None)
                )
                if step is None
                else step
            )
            if not self._queue_ok_locked():
                return None
            buf = self._buffers[stream]
            buf.append({"t": now, "step": st, **payload})
            self._pending += 1
            self._records += 1
            if len(buf) >= self._limits.batch_records and not self._wake.is_set():
                self._wake.set()
            return dict(ref) if (bfield == "blob" and ref is not None) else True

    def histogram(
        self,
        key: str,
        values: object = None,
        *,
        step: _OptInt = None,
        bins: int = 64,
        range: tuple[float, float] | None = None,  # noqa: A002
        counts: tp.Sequence[object] | None = None,
        edges: tp.Sequence[object] | None = None,
        axes: _OptMap = None,
    ) -> None:
        """Record a distribution at ``step``, binned locally so only counts travel."""
        if self._finished:
            return
        self._validate_name(key, "histogram key")
        _check_step(step)
        binned = _rich.histogram_body(values, bins, range, counts, edges)
        xm, inv = self._validate_axes(axes)
        pl = {"key": key, **binned, "n": sum(tp.cast(list[int], binned["counts"])), **({"x": xm} if xm else {})}
        kg = (self._hist_keys, key, self._limits.max_hist_keys)
        self._submit(fmt.STREAM_HIST, "hist", pl, step, self.active, invalid=inv, key_gate=kg, default_zero=True)

    def episode(
        self,
        ret: object,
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
    ) -> None:
        """Record one finished RL episode."""
        if self._finished:
            return
        val = _rich.number("ret", ret)
        ensure(kind in fmt.EPISODE_KINDS, f"kind must be one of {', '.join(fmt.EPISODE_KINDS)}")
        ensure(success is None or isinstance(success, bool), "success must be a boolean", TypeError)
        _check_step(step)
        ensure(seed is None or (not isinstance(seed, bool) and isinstance(seed, int)), "seed must be int", TypeError)
        extras: dict[str, float | str] = {}
        if extra is not None:
            ensure(isinstance(extra, tp.Mapping), "extra must be a mapping of names to numbers", TypeError)
            ensure(len(extra) <= _MAX_EXTRA, f"extra accepts at most {_MAX_EXTRA} fields")
            for k, v in extra.items():
                extras[self._validate_name(k, "extra field")] = fmt.encode_value(_rich.number(k, v))
        xm, inv = self._validate_axes(axes)
        oi = _rich.optional_int
        lb = _rich.label
        body: dict[str, object] = {"ret": fmt.encode_value(val), "length": oi(length, "length", minimum=0)}
        body.update(success=success, kind=kind, seed=seed, actor=lb(actor, "actor", _MAX_ACTOR))
        body.update(env=lb(env, "env", _MAX_ENV), checkpoint=lb(checkpoint, "checkpoint", _MAX_CHECKPOINT))
        body.update(policy_version=oi(policy_version, "policy_version", minimum=0), x=xm, extra=extras)
        body["learner_version"] = oi(learner_version, "learner_version", minimum=0)
        lim = self._limits.max_episodes_per_s
        self._submit(fmt.STREAM_EPISODES, "episode", body, step, self.episodes_active, invalid=inv, rate_limit=lim)

    def rollout(
        self,
        steps: object = None,
        *,
        tracks: _OptMap = None,
        actions: object = None,
        action_names: object = None,
        every: int = 1,
        episode_id: str | int | None = None,
        actor: str | int | None = None,
        env: _OptStr = None,
        kind: str = "train",
        policy_version: _OptInt = None,
        video: object = None,
        fps: float | None = None,
        video_type: str = "video/mp4",
        step: _OptInt = None,
        axes: _OptMap = None,
    ) -> bool:
        """Record a sampled trajectory: per-step tracks, actions, and optional video."""
        if self._finished:
            return False
        ensure(not isinstance(every, bool) and isinstance(every, int) and every >= 1, "every must be positive int")
        ensure(kind in fmt.EPISODE_KINDS, f"kind must be one of {', '.join(fmt.EPISODE_KINDS)}")
        _check_step(step)
        body = _rich.rollout_body(steps, tracks, actions, action_names)
        ep_id = _rich.label(episode_id, "episode_id")
        lb = _rich.label
        body.update(actor=lb(actor, "actor", _MAX_ACTOR), env=lb(env, "env", _MAX_ENV), kind=kind)
        body["policy_version"] = _rich.optional_int(policy_version, "policy_version", minimum=0)
        fps_v = None if fps is None else _rich.number("fps", fps)
        ensure(fps_v is None or (math.isfinite(fps_v) and fps_v > 0), "fps must be a positive finite number")
        media: tuple[bytes, str] | None = None
        if video is not None:
            ct = _rich.media_type(video, None, default=video_type)
            ensure(ct.startswith("video/"), "video must be a video media type")
            if (media := self._read_media(video, ct, active=self.episodes_active)) is None:
                return False
        xm, inv = self._validate_axes(axes)
        body.update(fps=fps_v, x=xm)
        opt = {"invalid": inv, "media": media, "blob_field": "video", "every": every}
        opt["auto_id"] = ("_rollout_calls", "episode_id", ep_id, "")
        return bool(self._submit(fmt.STREAM_ROLLOUTS, "rollout", body, step, self.episodes_active, **opt))

    def completions(
        self,
        prompt: str,
        responses: tp.Sequence[str],
        *,
        rewards: object = None,
        advantages: object = None,
        group: str | int | None = None,
        answer: _OptStr = None,
        tokens: object = None,
        kl: object = None,
        truncated: object = None,
        policy_version: _OptInt = None,
        step: _OptInt = None,
    ) -> None:
        """Record one LLM-RL completion group (GRPO-style)."""
        if self._finished:
            return
        _check_step(step)
        kw = {"rewards": rewards, "advantages": advantages, "answer": answer, "tokens": tokens, "kl": kl}
        body, clipped = _rich.completions_body(prompt, responses, **kw, truncated=truncated)
        body["policy_version"] = _rich.optional_int(policy_version, "policy_version", minimum=0)
        aid = ("_completion_groups", "group", _rich.label(group, "group"), "g")
        self._submit(fmt.STREAM_COMPLETIONS, "completions", body, step, self.active, invalid=clipped, auto_id=aid)

    def table(self, key: str, rows: object, *, columns: tp.Sequence[str] | None = None, step: _OptInt = None) -> None:
        """Record a bounded table snapshot (at most 1000 rows, 64 columns) at ``step``."""
        if self._finished:
            return
        self._validate_name(key, "table key")
        _check_step(step)
        names, cells, clipped = _rich.table_body(rows, columns)
        pl = {"key": key, "columns": names, "rows": cells}
        kg = (self._table_keys, key, self._limits.max_media_keys)
        self._submit(fmt.STREAM_TABLES, "table", pl, step, self.active, invalid=clipped, key_gate=kg)

    def media(
        self,
        key: str,
        data_or_path: object,
        *,
        content_type: _OptStr = None,
        caption: _OptStr = None,
        step: _OptInt = None,
    ) -> dict[str, object] | None:
        """Upload an image, video, or audio file and record it under ``key``."""
        if self._finished:
            return None
        self._validate_name(key, "media key")
        _check_step(step)
        txt = None if caption is None else _rich.clip_text(caption, "caption", _rich.MAX_CAPTION)
        if (media := self._read_media(data_or_path, content_type, active=self.active)) is None:
            return None
        pl: dict[str, object] = {"key": key, "caption": None if txt is None else txt[0]}
        kg = (self._media_keys, key, self._limits.max_media_keys)
        inv = int(txt[1]) if txt else 0
        res = self._submit(fmt.STREAM_MEDIA, "media", pl, step, self.active, invalid=inv, key_gate=kg, media=media)
        return res if isinstance(res, dict) else None

    def blob(self, data_or_path: object, *, content_type: _OptStr = None) -> dict[str, object] | None:
        """Upload media bytes without a media record, for use as a :meth:`table` cell."""
        if self._finished or (media := self._read_media(data_or_path, content_type, active=self.active)) is None:
            return None
        with self._lock:
            if self._finished:
                return None
            self._stats_dirty = True
            return None if (ref := self._enqueue_blob_locked(*media)) is None else dict(ref)

    def _append_meta(self, op: str, field_name: str, payload: dict[str, object], *, merge: bool = False) -> None:
        if not self.active or self._finished:
            return
        with self._lock:
            if self._finished:
                return
            if merge:
                self._config.update(payload)
            if self._queue_ok_locked():
                val = dict(self._config) if merge else payload
                self._buffers[fmt.STREAM_META].append({"op": op, "t": self._clock(), field_name: val})
                self._pending += 1

    def config(self, values: tp.Mapping[str, object]) -> None:
        """Merge ``values`` into the run configuration (later values win)."""
        if self._finished:
            return
        ensure(isinstance(values, tp.Mapping), "config must be a mapping", TypeError)
        safe = _jsonable(dict(values))
        assert isinstance(safe, dict)
        self._append_meta(fmt.META_CONFIG, "config", safe, merge=True)

    def summary(self, **values: object) -> None:
        """Set run-level summary values; later values win."""
        if not self._finished:
            self._append_meta(fmt.META_SUMMARY, "summary", tp.cast(dict[str, object], _jsonable(values)))

    def flush(self, timeout: float | None = None) -> bool:
        """Write everything buffered now; returns whether all records reached the store."""
        return True if (not (self.active or self.episodes_active) or self._finished) else self._flush(False, timeout)

    def finish(self, status: str = "finished", *, timeout: float = _DEFAULT_FINISH_TIMEOUT_S) -> bool:
        """Record a terminal status, flush, and stop the background writer."""
        if self._finished:
            return True
        ensure(status in fmt.FINISH_STATUSES, f"status must be one of {', '.join(fmt.FINISH_STATUSES)}")
        with self._lock:
            if self._finished:
                return True
            self._finished = True
        if not (self.active or self.episodes_active):
            return True
        with suppress(Exception):
            atexit.unregister(self._at_exit)
        try:
            return self._flush(False, timeout, final=True, status=status)
        finally:
            self._stop.set()
            self._wake.set()

    def stats(self) -> dict[str, object]:
        """Return this writer's cumulative counters (records, drops, spills)."""
        with self._lock:
            return {"records": self._records, "dropped": dict(self._dropped), "spilled": self._spilled}

    def __enter__(self) -> Run:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: object) -> None:
        st = "finished" if exc_type is None else ("aborted" if issubclass(exc_type, KeyboardInterrupt) else "failed")
        self.finish(st)

    def __repr__(self) -> str:
        return f"Run(id={self.id!r}, attempt={self.attempt}, rank={self.rank}, active={self.active})"

    def _read_media(self, source: object, content_type: _OptStr, *, active: bool) -> tuple[bytes, str] | None:
        ctype = _rich.media_type(source, content_type)
        if not active or self._finished:
            return None
        try:
            return _rich.read_media(source, ctype)
        except OSError:
            with self._lock:
                if not self._finished:
                    self._dropped["invalid"] += 1
                    self._stats_dirty = True
            return None

    def _queue_ok_locked(self) -> bool:
        if self._pending + self._upload_pending >= self._limits.max_queued:
            self._dropped["queue"] += 1
            self._stats_dirty = True
            return False
        return True

    def _stats_rec_locked(self) -> dict[str, object]:
        self._stats_dirty = False
        self._last_stats = self._clock()
        rec = {"op": fmt.META_STATS, "t": self._last_stats, "records": self._records}
        return {**rec, "dropped": dict(self._dropped), "spilled": self._spilled}

    def _seg_key_locked(self, stream: str) -> str:
        name = fmt.SegmentName(attempt=self.attempt, rank=self.rank, writer=self._writer, seq=self._seq)
        self._seq += 1
        return fmt.segment_key(self.id, stream, name)

    def _drain(self, *, force_stats: bool) -> _UploadBatch:
        with self._lock:
            el = self._clock() - self._last_stats
            hb = self.active and not self._finished and el >= _HEARTBEAT_INTERVAL_S
            if force_stats or (self._stats_dirty and el >= _STATS_INTERVAL_S) or hb:
                self._buffers[fmt.STREAM_META].append(self._stats_rec_locked())
            pls = [_Upload(k, d, 0, blob=True) for k, d in self._blob_queue]
            pls += [_Upload(self._seg_key_locked(s), None, len(r), raw_records=r) for s, r in self._buffers.items() if r]
            self._blob_queue = []
            self._buffers = {s: [] for s in fmt.STREAMS}
            self._pending = 0
            batch = _UploadBatch(pls)
            self._upload_pending += sum(max(1, p.records) for p in pls)
            self._inflight.append(batch)
        for p in pls:
            if p.data is None:
                with batch.retain_lock:
                    p.ensure_bytes()
        return batch

    def _release_locked(self, batch: _UploadBatch) -> None:
        if batch in self._inflight:
            self._inflight.remove(batch)
            self._upload_pending -= sum(max(1, p.records) for p in batch.payloads)

    def _flush(self, force_stats: bool, timeout: float | None, *, final: bool = False, status: _OptStr = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        batch = self._drain(force_stats=force_stats)
        batch.final = final
        batch.terminal = status
        with self._lock:
            closed = self._finished and not final
            if final:
                batch.wait_for = tuple(p for p in self._inflight if p is not batch)
            if not batch.expired and not closed:
                self._batches.append(batch)
            waiting = [*batch.wait_for, batch] if final else [batch]
        if closed:
            self._expire_batch(batch)
            return not batch.payloads
        self._wake.set()
        clean = True
        for pending in waiting:
            if not pending.done.wait(None if deadline is None else max(0.0, deadline - time.monotonic())):
                self._expire_batch(pending)
            clean = pending.clean and clean
        return clean

    def _retain(self, p: _Upload) -> None:
        if p.done or p.retained:
            return
        p.retained = True
        data = p.ensure_bytes()
        if not self._spill_bytes(p.key, data, p.records) and p.blob:
            with self._lock:
                self._blob_shas.discard(p.key.rsplit("/", 1)[-1])
                self._blob_total -= len(data)

    def _final_payload(self, batch: _UploadBatch) -> _Upload | None:
        with self._lock:
            if not (self.active or self._stats_dirty or self._records):
                return None
            recs = [self._stats_rec_locked()]
            if self.active and batch.terminal is not None:
                recs.append({"op": fmt.META_FINISH, "t": self._clock(), "status": batch.terminal})
            return _Upload(self._seg_key_locked(fmt.STREAM_META), fmt.encode_segment(recs), len(recs))

    def _expire_batch(self, batch: _UploadBatch) -> None:
        with batch.retain_lock:
            if batch.done.is_set():
                return
            batch.expired = True
            batch.clean = False
            for p in batch.payloads:
                self._retain(p)
            if batch.final and not batch.finalized:
                batch.finalized = True
                if (fin := self._final_payload(batch)) is not None:
                    self._retain(fin)
            with self._lock:
                self._release_locked(batch)
                if batch in self._batches:
                    self._batches.remove(batch)
            batch.done.set()

    def _process_batch(self, batch: _UploadBatch) -> None:
        def _send(p: _Upload) -> None:
            try:
                self._store.put(p.key, p.ensure_bytes())
            except Exception:
                with batch.retain_lock:
                    batch.clean = False
                    self._retain(p)
            else:
                p.done = True

        try:
            if not batch.expired:
                batch.clean = self._retry_backlog() and batch.clean
            for p in batch.payloads:
                if batch.expired:
                    break
                _send(p)
            with batch.retain_lock:
                fin = self._final_payload(batch) if batch.final and not batch.expired else None
                if fin is not None:
                    batch.finalized = True
                    with self._lock:
                        batch.payloads.append(fin)
                        self._upload_pending += max(1, fin.records)
            if fin is not None:
                _send(fin)
        finally:
            with self._lock:
                self._release_locked(batch)
            batch.done.set()

    def _enqueue_blob_locked(self, data: bytes, content_type: str) -> dict[str, object] | None:
        ref = _rich.blob_ref(data, content_type)
        if (digest := tp.cast(str, ref["sha256"])) in self._blob_shas:
            return ref
        q_full = len(self._blob_queue) + self._upload_pending >= self._limits.max_queued
        if self._blob_total + len(data) > self._limits.max_blob_bytes or q_full:
            self._dropped["queue"] += 1
            return None
        self._blob_shas.add(digest)
        self._blob_total += len(data)
        self._blob_queue.append((fmt.blob_key(self.id, digest), data))
        if not self._wake.is_set():
            self._wake.set()
        return ref

    def _spill_bytes(self, key: str, data: bytes, records: int) -> bool:
        stem = key.replace("/", "__")
        payload = self._spill_dir / f"{stem}.seg"
        marker = self._spill_dir / f"{stem}.json"
        try:
            with self._spill_lock:
                self._spill_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                payload.write_bytes(data)
                marker.write_text(json.dumps({"store": self._store.root, "key": key, "records": records}))
        except Exception:
            with self._lock:
                self._dropped["queue"] += max(1, records)
                self._stats_dirty = True
            return False
        with self._lock:
            self._spill_backlog.append((marker, payload, key, records))
            del self._spill_backlog[: max(0, len(self._spill_backlog) - min(256, self._limits.max_queued))]
            self._spilled += records
            self._stats_dirty = True
        return True

    def _retry_backlog(self) -> bool:
        while True:
            with self._lock:
                if not self._spill_backlog:
                    return True
                entry = self._spill_backlog[0]
            marker, payload, key, _ = entry
            try:
                self._store.put(key, payload.read_bytes())
            except FileNotFoundError:
                pass
            except Exception:
                return False
            with self._lock:
                if entry in self._spill_backlog:
                    self._spill_backlog.remove(entry)
            for p in (marker, payload):
                with suppress(OSError):
                    p.unlink()

    def _loop(self) -> None:
        while True:
            self._wake.wait(self._flush_interval_s)
            self._wake.clear()
            while True:
                with self._lock:
                    batch = next((p for p in self._batches if all(q.done.is_set() for q in p.wait_for)), None)
                    if batch is not None:
                        self._batches.remove(batch)
                    finished = self._finished
                if batch is None:
                    break
                self._process_batch(batch)
            if self._stop.is_set():
                return
            if not finished:
                self._process_batch(self._drain(force_stats=False))

    def _at_exit(self) -> None:
        with suppress(Exception):
            self.finish("failed" if _UNCAUGHT else "finished", timeout=10.0)


def _resolve_store(uri: _OptStr, project: _OptStr, env: tp.Mapping[str, str], use_default: bool) -> TrackingStore:
    root = uri if uri is not None and uri != "" else env.get(fmt.TRACKING_URI_ENV)
    from_default = False
    if not root:
        scope = fmt.validate_run_id(project or "default")
        if use_default:
            with suppress(OSError):
                from eyvan.storage import resolve_default_tracking_uri

                root = resolve_default_tracking_uri(project=scope, org=DEFAULT_ORG)
            from_default = root is not None
        root = root or f"{DEFAULT_LOCAL_STORE}/{DEFAULT_ORG}/{scope}"
    elif isinstance(root, str) and root.strip():
        storage_mod: tp.Any = None
        if use_default:
            with suppress(ImportError):
                import eyvan.storage as storage_mod
        known = collect_known_store_roots(env=env, default_local_store=DEFAULT_LOCAL_STORE, storage=storage_mod)
        root = scope_tracking_uri(root, project=project, org=DEFAULT_ORG, known_store_roots=known)
    if from_default and root.startswith("gs://"):
        from eyvan.storage import default_gcp_token_provider
        from eyvan.track._gcs import GcsTrackingStore

        return GcsTrackingStore(root, token_provider=default_gcp_token_provider())
    try:
        return store_for_uri(root)
    except (OSError, RuntimeError) as exc:
        return _UnavailableTrackingStore(root, str(exc))


def start(
    name: _OptStr = None,
    *,
    project: _OptStr = None,
    group: _OptStr = None,
    tags: tp.Iterable[str] = (),
    config: _OptMap = None,
    run_id: _OptStr = None,
    uri: _OptStr = None,
    spill_dir: str | os.PathLike[str] | None = None,
    ranks: str = "zero",
    episode_ranks: str = "all",
    limits: TrackLimits | None = None,
    flush_interval_s: float = 5.0,
    store: TrackingStore | None = None,
    environment: tp.Mapping[str, str] | None = None,
    clock: Clock | None = None,
    auto_name: bool | None = None,
    owner: _OptStr = None,
    visibility: _OptStr = None,
    experiment: _OptStr = None,
) -> Run:
    """Start (or resume) a tracked run."""
    env = os.environ if environment is None else environment
    for fn, v in (("ranks", ranks), ("episode_ranks", episode_ranks)):
        ensure(v in {"zero", "all"}, f'{fn} must be "zero" or "all"')
    for fn, v in (("name", name), ("group", group), ("owner", owner), ("experiment", experiment)):
        ensure(v is None or (isinstance(v, str) and bool(v.strip()) and len(v) <= _MAX_NAME), f"invalid {fn}")
    ensure(auto_name is None or isinstance(auto_name, bool), "auto_name must be a boolean or None")
    ensure(visibility is None or (isinstance(visibility, str) and visibility in VALID_VISIBILITIES), "bad visibility")
    tag_list = tuple(tags)
    ensure(len(tag_list) <= _MAX_TAGS and all(isinstance(t, str) and 1 <= len(t) <= 64 for t in tag_list), "bad tags")
    ok_fi = isinstance(flush_interval_s, int | float) and not isinstance(flush_interval_s, bool) and flush_interval_s > 0
    ensure(ok_fi, "invalid flush_interval_s")
    workload_id = env.get("EYVAN_WORKLOAD_ID") or None
    resolved_owner: _OptStr = (
        owner.strip() if owner is not None else ((env.get("EYVAN_WORKLOAD_OWNER") or "").strip()[:_MAX_NAME] or None)
    )
    if resolved_owner is None and owner is None:
        with suppress(Exception):
            resolved_owner = getpass.getuser().strip()[:_MAX_NAME] or None
    should_auto = (run_id is None and workload_id is None) if auto_name is None else auto_name
    eff_name = generate_run_name() if (name is None and should_auto) else name
    if run_id is not None:
        rid = fmt.validate_run_id(run_id)
    elif workload_id is not None:
        rid = fmt.run_id_for_workload(workload_id)
    else:
        slug = _SLUG_UNSAFE.sub("-", eff_name or "run").strip("-._")[:80] or "run"
        rid = fmt.validate_run_id(f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}")
    attempt = _env_int(env, ("EYVAN_ATTEMPT",), 1, fmt.MAX_ATTEMPT)
    rank = _env_int(env, ("EYVAN_DISTRIBUTED_PROCESS_ID", "JAX_PROCESS_ID"), 0, fmt.MAX_RANK)
    r_store = store if store is not None else _resolve_store(uri, project, env, environment is None)
    spill_root = Path(DEFAULT_SPILL_DIR if spill_dir is None else spill_dir)
    with suppress(OSError, RuntimeError):
        spill_root = spill_root.expanduser()
    spec: dict[str, tp.Any] = {"run_id": rid, "name": eff_name or rid, "group": group, "tags": tag_list}
    spec.update(store=r_store, spill_dir=spill_root / rid, attempt=attempt, rank=rank, workload_id=workload_id)
    spec.update(owner=resolved_owner, visibility=visibility, experiment=experiment.strip() if experiment else None)
    spec.update(active=ranks == "all" or rank == 0, episodes_active=episode_ranks == "all" or rank == 0)
    spec.update(limits=limits or TrackLimits(), flush_interval_s=float(flush_interval_s), clock=clock or time.time)
    run = Run(spec)
    if config is not None:
        run.config(config)
    return run


def replay_spill(spill_dir: str | os.PathLike[str], *, store_uri: _OptStr = None) -> ReplayResult:
    """Upload segments a run spilled locally, deleting each one once stored."""
    root = Path(spill_dir).expanduser()
    if not root.exists():
        return ReplayResult(replayed=0, failed=0)
    stores: dict[str, TrackingStore] = {}
    replayed = 0
    failed = 0
    errors = []
    for marker in sorted(root.rglob("*.json")):
        payload = marker.with_suffix(".seg")
        try:
            meta = json.loads(marker.read_text())
            key = meta["key"]
            target = store_uri or meta["store"]
            ensure(isinstance(key, str) and isinstance(target, str), "spill marker missing key or store")
            (stores.get(target) or stores.setdefault(target, store_for_uri(target))).put(key, payload.read_bytes())
        except Exception as exc:
            failed += 1
            errors.append(f"{marker.name}: {exc}")
            continue
        replayed += 1
        for p in (marker, payload):
            with suppress(OSError):
                p.unlink()
    return ReplayResult(replayed=replayed, failed=failed, errors=tuple(errors))


__all__ = (
    "DEFAULT_LOCAL_STORE",
    "DEFAULT_SPILL_DIR",
    "ReplayResult",
    "Run",
    "TrackLimits",
    "generate_run_name",
    "replay_spill",
    "start",
)
