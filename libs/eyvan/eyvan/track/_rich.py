# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure validation and record builders for histograms, rollouts, completions, tables, and media."""

from __future__ import annotations

import bisect
import hashlib
import itertools
import math
import os
import re
import typing as tp
from pathlib import Path

from eyvan.track import _format as fmt
from eyvan.track._format import ensure

MAX_ROLLOUT_STEPS = 10_000
MAX_TRACKS = 32
MAX_ACTION_NAMES = 256
MAX_TEXT = 32_768
MAX_CELL_TEXT = 4096
MAX_COLUMNS = 64
MAX_ROWS = 1000
MAX_GROUP_SIZE = 64
MAX_CAPTION = 1024
MAX_LABEL = 128
MAX_BLOB_BYTES = 64 * 1024 * 1024
_ZERO_STD = 1e-8
_KEY = re.compile(r"[A-Za-z0-9_./-]{1,128}")
_EXTENSIONS: dict[str, str] = {ext: ctype for ctype, ext in fmt.MEDIA_TYPES.items()} | {"jpeg": "image/jpeg"}
_BLOB_FIELDS = frozenset(("sha256", "content_type", "bytes"))


def check_name(value: object, what: str) -> str:
    msg = f"invalid {what} {value!r}: use 1-128 characters from letters, digits, '_', '.', '/', '-'"
    ensure(isinstance(value, str) and bool(_KEY.fullmatch(value)), msg)
    return tp.cast(str, value)


def label(value: object, what: str, limit: int = MAX_LABEL) -> str | None:
    if value is None:
        return None
    ensure(not isinstance(value, bool) and isinstance(value, str | int), f"{what} must be a string", TypeError)
    txt = str(value)
    ensure(1 <= len(txt) <= limit, f"{what} must be 1-{limit} characters")
    return txt


def number(what: str, value: object) -> float:
    if (vt := type(value)) is float:
        return tp.cast(float, value)
    if vt is int or isinstance(value, bool | int | float):
        return float(tp.cast(float, value))
    ensure(not isinstance(value, str | bytes | bytearray), f"{what} must be a number, got {vt.__name__}", TypeError)
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{what} must be a number, got {vt.__name__}") from exc


def optional_int(value: object, what: str, *, minimum: int | None = None) -> int | None:
    if value is None:
        return None
    if callable(item := getattr(value, "item", None)) and not isinstance(value, int | float | str | bytes):
        value = item()
    ensure(not isinstance(value, bool | str | bytes), f"{what} must be an integer", TypeError)
    if isinstance(value, float):
        ensure(value.is_integer(), f"{what} must be an integer", TypeError)
        value = int(value)
    ensure(isinstance(value, int), f"{what} must be an integer", TypeError)
    ensure(minimum is None or tp.cast(int, value) >= minimum, f"{what} must be at least {minimum}")
    return tp.cast(int, value)


def finite_or_none(value: object, what: str) -> float | None:
    return None if value is None else (res if math.isfinite(res := number(what, value)) else None)


def sequence(value: object, what: str) -> list[object]:
    ensure(not isinstance(value, str | bytes | bytearray | tp.Mapping), f"{what} must be a sequence", TypeError)
    if callable(tolist := getattr(value, "tolist", None)):
        value = tolist()
    ensure(isinstance(value, list | tuple | tp.Iterable), f"{what} must be a sequence", TypeError)
    return list(tp.cast(tp.Iterable[object], value))


def clip_text(value: object, what: str, limit: int) -> tuple[str, bool]:
    ensure(isinstance(value, str), f"{what} must be a string", TypeError)
    s = tp.cast(str, value)
    return (s[:limit], True) if len(s) > limit else (s, False)


def scaled_mean_std(values: list[float]) -> tuple[float, float, float]:
    if not (scale := max(abs(v) for v in values)):
        return 0.0, 0.0, 0.0
    scaled = [v / scale for v in values]
    mean = math.fsum(scaled) / len(scaled)
    return scale, mean, math.sqrt(math.fsum((v - mean) ** 2 for v in scaled) / len(scaled))


def _flatten_floats(values: object) -> list[float]:
    if callable(tolist := getattr(values, "tolist", None)):
        values = tolist()
    if isinstance(values, int | float) and not isinstance(values, bool):
        return [float(values)]
    out = []
    stack = [values]
    while stack:
        item = stack.pop()
        if isinstance(item, list | tuple):
            stack.extend(reversed(item))
        elif isinstance(item, bool | int | float):
            out.append(float(item))
        elif isinstance(item, str | bytes) or not hasattr(item, "__iter__"):
            out.append(number("histogram", item))
        else:
            stack.extend(reversed(list(item)))  # type: ignore[call-overload]
    return out


def histogram_body(
    values: object,
    bins: int,
    vrange: tuple[float, float] | None,
    counts: tp.Sequence[object] | None,
    edges: tp.Sequence[object] | None,
) -> dict[str, object]:
    """Validate pre-binned counts/edges or bin ``values`` locally into a histogram body."""
    ensure((values is None) != (counts is None), "pass either values or counts (with edges), not both")
    if counts is not None:
        ensure(edges is not None, "counts require edges")
        el = [number("edges", e) for e in tp.cast(tp.Sequence[object], edges)]
        cl = [optional_int(c, "counts", minimum=0) for c in counts]
        ensure(
            1 <= len(cl) <= fmt.MAX_HIST_BINS and len(el) == len(cl) + 1,
            f"need 1-{fmt.MAX_HIST_BINS} counts and len+1 edges",
        )
        ensure(
            all(math.isfinite(e) for e in el) and all(b > a for a, b in itertools.pairwise(el)),
            "edges must be finite and increasing",
        )
        out: dict[str, object] = {"edges": el, "counts": cl, "under": 0, "over": 0, "nonfinite": 0}
        return {**out, "min": None, "max": None, "mean": None, "std": None}
    ok_bins = not isinstance(bins, bool) and isinstance(bins, int) and 1 <= bins <= fmt.MAX_HIST_BINS
    ensure(ok_bins, f"bins must be 1..{fmt.MAX_HIST_BINS}")
    flat = _flatten_floats(values)
    fin = [v for v in flat if math.isfinite(v)]
    if vrange is not None:
        lo, hi = (number("range", b) for b in vrange)
        ensure(math.isfinite(lo) and math.isfinite(hi) and lo < hi, "range must be two finite numbers with low < high")
    elif not fin:
        lo = 0.0
        hi = 1.0
    else:
        lo = min(fin)
        hi = max(fin)
        if lo == hi:
            pad = max(0.5, math.ulp(lo) * bins)
            lo = lo - pad if math.isfinite(lo - pad) else lo
            hi = hi + pad if math.isfinite(hi + pad) else hi
    w = hi - lo
    raw = [lo + w * (i / bins) if math.isfinite(w) else lo * (1 - i / bins) + hi * (i / bins) for i in range(bins + 1)]
    raw[0] = lo
    raw[-1] = hi
    el = list(dict.fromkeys(raw))
    cnt = [0] * (len(el) - 1)
    under = 0
    over = 0
    for v in fin:
        if v < lo:
            under += 1
        elif v > hi:
            over += 1
        else:
            cnt[min(len(cnt) - 1, bisect.bisect_right(el, v) - 1)] += 1
    if fin:
        f_lo = min(fin)
        f_hi = max(fin)
        sc, m, s = scaled_mean_std(fin)
        st = (f_lo, f_hi, max(-1.0, min(1.0, m)) * sc, min(1.0, s) * sc) if sc else (f_lo, f_hi, 0.0, 0.0)
    else:
        st = (None, None, None, None)
    out = {"edges": el, "counts": cnt, "under": under, "over": over, "nonfinite": len(flat) - len(fin)}
    return {**out, "min": st[0], "max": st[1], "mean": st[2], "std": st[3]}


def rollout_body(steps: object, tracks: object, actions: object, action_names: object) -> dict[str, object]:
    """Return ``length``, ``tracks``, ``actions``, ``action_names``, and ``ret`` of a rollout."""
    t_vals: dict[str, list[object]] = {}
    a_vals: list[object] | None = None
    if steps is not None:
        ensure(tracks is None and actions is None, "pass steps, or tracks and/or actions, not both")
        rows = sequence(steps, "steps")
        ensure(all(isinstance(r, tp.Mapping) for r in rows), "each rollout step must be a mapping", TypeError)
        names = list(dict.fromkeys(check_name(n, "track name") for r in rows for n in r if n != "action"))  # type: ignore[attr-defined]
        t_vals = {n: [r.get(n) for r in rows] for n in names}  # type: ignore[union-attr]
        if any("action" in r for r in rows):  # type: ignore[operator]
            a_vals = [r.get("action") for r in rows]  # type: ignore[union-attr]
    else:
        ensure(tracks is not None or actions is not None, "a rollout needs steps, tracks or actions")
        if tracks is not None:
            ensure(isinstance(tracks, tp.Mapping), "tracks must be a mapping of track names to sequences", TypeError)
            t_vals = {check_name(n, "track name"): sequence(v, f"track {n!r}") for n, v in tracks.items()}
        if actions is not None:
            a_vals = sequence(actions, "actions")
    ensure(len(t_vals) <= MAX_TRACKS, f"a rollout accepts at most {MAX_TRACKS} tracks")
    lens = {len(v) for v in t_vals.values()} | ({len(a_vals)} if a_vals is not None else set())
    ensure(len(lens) == 1, "every track and the actions must have the same length")
    ensure(1 <= (length := lens.pop()) <= MAX_ROLLOUT_STEPS, f"a rollout must have 1-{MAX_ROLLOUT_STEPS} steps")
    enc = {
        n: [None if v is None else fmt.encode_value(number(f"track {n!r}", v)) for v in vs] for n, vs in t_vals.items()
    }
    if action_names is not None:
        n_out = [label(n, "action name", 64) or "" for n in sequence(action_names, "action_names")]
    else:
        n_out = None
    ensure(n_out is None or len(n_out) <= MAX_ACTION_NAMES, f"at most {MAX_ACTION_NAMES} action names")
    rews = [r for v in enc.get("reward", ()) if v is not None and math.isfinite(r := fmt.decode_value(v))]
    acts = None if a_vals is None else [optional_int(a, "action") for a in a_vals]
    out: dict[str, object] = {"length": length, "tracks": enc, "actions": acts, "action_names": n_out}
    out["ret"] = math.fsum(rews) if rews else None
    return out


def group_advantages(totals: list[float]) -> list[float]:
    """Group-normalized advantages ``(r - mean) / std``; all zero when the group has no variance."""
    if not (fin := [v for v in totals if math.isfinite(v)]):
        return [0.0] * len(totals)
    sc, mean, std = scaled_mean_std(fin)
    if not sc or not std or std < _ZERO_STD / sc:
        return [0.0] * len(totals)
    return [(v / sc - mean) / std if math.isfinite(v) else math.nan for v in totals]


def completions_body(prompt: object, responses: object, **kw: object) -> tuple[dict[str, object], int]:
    """Return the completion-group fields and how many texts had to be clipped."""
    rewards = kw.get("rewards")
    advantages = kw.get("advantages")
    answer = kw.get("answer")
    tokens = kw.get("tokens")
    kl = kw.get("kl")
    truncated = kw.get("truncated")
    prompt_text, cut = clip_text(prompt, "prompt", MAX_TEXT)
    clipped = int(cut)
    texts = []
    for i, resp in enumerate(sequence(responses, "responses")):
        t, cut = clip_text(resp, f"responses[{i}]", MAX_TEXT)
        texts.append(t)
        clipped += cut
    ensure(1 <= (size := len(texts)) <= MAX_GROUP_SIZE, f"a completion group needs 1-{MAX_GROUP_SIZE} responses")

    def per(vals: object, what: str) -> list[object]:
        items = sequence(vals, what)
        ensure(len(items) == size, f"{what} must have one entry per response ({size})")
        return items

    comps: dict[str, list[float]] = {}
    if rewards is None:
        totals = [math.nan] * size
    elif isinstance(rewards, tp.Mapping):
        ensure(bool(rewards), "rewards mapping must name at least one component")
        for n, vs in rewards.items():
            comps[check_name(n, "reward component")] = [number(f"rewards[{n!r}]", v) for v in per(vs, f"rewards[{n!r}]")]
        totals = [sum(col[i] for col in comps.values()) for i in range(size)]
    else:
        totals = [number("rewards", v) for v in per(rewards, "rewards")]
    adv = (
        group_advantages(totals)
        if advantages is None
        else [number("advantages", v) for v in per(advantages, "advantages")]
    )
    toks = [optional_int(v, "tokens", minimum=0) for v in per(tokens, "tokens")] if tokens is not None else [None] * size
    kls = [finite_or_none(v, "kl") for v in per(kl, "kl")] if kl is not None else [None] * size
    truncs: list[object] = per(truncated, "truncated") if truncated is not None else [None] * size
    ensure(all(v is None or isinstance(v, bool) for v in truncs), "truncated entries must be bool or None", TypeError)
    ans = None
    if answer is not None:
        ans, cut = clip_text(answer, "answer", MAX_TEXT)
        clipped += cut
    ev = fmt.encode_value
    resps = []
    for i in range(size):
        rmap = {n: ev(col[i]) for n, col in comps.items()}
        r: dict[str, object] = {"text": texts[i], "rewards": rmap, "reward": ev(totals[i]), "advantage": ev(adv[i])}
        resps.append({**r, "tokens": toks[i], "kl": kls[i], "truncated": truncs[i]})
    return {"prompt": prompt_text, "answer": ans, "responses": resps}, clipped


def is_blob_ref(value: object) -> bool:
    if not isinstance(value, tp.Mapping) or set(value) != _BLOB_FIELDS:
        return False
    try:
        fmt.validate_sha256(value["sha256"])
    except ValueError:
        return False
    return value["content_type"] in fmt.MEDIA_TYPES and type(sz := value["bytes"]) is int and 0 <= sz <= MAX_BLOB_BYTES


def _cell(value: object) -> tuple[object, bool]:
    if value is None or isinstance(value, bool | int):
        return value, False
    if isinstance(value, str):
        return clip_text(value, "table cell", MAX_CELL_TEXT)
    if isinstance(value, float):
        return fmt.encode_value(value), False
    if isinstance(value, tp.Mapping):
        ensure(is_blob_ref(value), "a mapping table cell must be a BlobRef returned by Run.blob()", TypeError)
        return dict(value), False
    if callable(item := getattr(value, "item", None)) and isinstance(conv := item(), bool | int | float | str):
        return _cell(conv)
    raise TypeError(f"unsupported table cell type {type(value).__name__}")


def table_body(rows: object, columns: object) -> tuple[list[str], list[list[object]], int]:
    """Return validated columns, rows, and how many string cells were clipped."""
    rlist = sequence(rows, "rows")
    ensure(len(rlist) <= MAX_ROWS, f"a table accepts at most {MAX_ROWS} rows")
    if columns is None:
        ensure(
            bool(rlist) and all(isinstance(r, tp.Mapping) for r in rlist), "columns required unless rows are mappings"
        )
        names: list[object] = list(dict.fromkeys(n for r in rlist for n in r))  # type: ignore[union-attr]
    else:
        names = sequence(columns, "columns")
    ensure(
        all(isinstance(n, str) and 1 <= len(n) <= MAX_LABEL for n in names), "column names must be 1-128 char strings"
    )
    ok_c = 1 <= len(names) <= MAX_COLUMNS and len(set(names)) == len(names)
    ensure(ok_c, f"a table needs 1-{MAX_COLUMNS} unique columns")
    cols = tp.cast(list[str], names)
    clipped = 0
    out = []
    for row in rlist:
        raw = [row.get(n) for n in cols] if isinstance(row, tp.Mapping) else sequence(row, "table row")
        ensure(len(raw) == len(cols), "every table row must have one value per column")
        cells = []
        for v in raw:
            c, cut = _cell(v)
            cells.append(c)
            clipped += cut
        out.append(cells)
    return cols, out, clipped


def media_type(data_or_path: object, content_type: str | None, *, default: str | None = None) -> str:
    """Validate media arguments and resolve the allowlisted type without doing I/O."""
    if isinstance(data_or_path, bytes | bytearray | memoryview):
        ensure((ctype := content_type or default) is not None, "content_type is required for raw bytes")
    elif isinstance(data_or_path, str | os.PathLike):
        p = Path(data_or_path)
        ensure(
            (ctype := content_type or _EXTENSIONS.get(p.suffix.lower().lstrip(".")) or default) is not None,
            f"cannot infer media type from {p.name!r}",
        )
    else:
        raise TypeError("media must be bytes or a file path")
    ensure(ctype in fmt.MEDIA_TYPES, f"unsupported media type {ctype!r}")
    return tp.cast(str, ctype)


def read_media(data_or_path: object, content_type: str | None, *, default: str | None = None) -> tuple[bytes, str]:
    """Read at most ``MAX_BLOB_BYTES + 1`` bytes; source OSErrors are handled by Run."""
    ctype = media_type(data_or_path, content_type, default=default)
    if isinstance(data_or_path, bytes | bytearray | memoryview):
        data = bytes(data_or_path)
    else:
        path = Path(data_or_path).expanduser()  # type: ignore[arg-type]
        ensure((sz := path.stat().st_size) <= MAX_BLOB_BYTES, f"media is {sz} bytes; limit is {MAX_BLOB_BYTES}")
        with path.open("rb") as src:
            data = src.read(MAX_BLOB_BYTES + 1)
    ensure(len(data) <= MAX_BLOB_BYTES, f"media is {len(data)} bytes; limit is {MAX_BLOB_BYTES}")
    return data, ctype


def blob_ref(data: bytes, content_type: str) -> dict[str, object]:
    return {"sha256": hashlib.sha256(data).hexdigest(), "content_type": content_type, "bytes": len(data)}
