# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Rich-stream boundary validation, deterministic aggregation, SQLite queries, and blob verification."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import statistics
import typing as tp
from bisect import bisect_left, bisect_right
from functools import partial
from itertools import pairwise

from eyvan.track._format import (
    EPISODE_KINDS,
    FINISH_STATUSES,
    FORMAT_VERSION,
    MAX_HIST_BINS,
    MEDIA_TYPES,
    META_OPS,
    SegmentName,
    blob_key,
    decode_value,
    encode_json,
    ensure,
    validate_sha256,
)
from eyvan.track._rich import _KEY as _METRIC_RE
from eyvan.track._rich import MAX_BLOB_BYTES
from eyvan.track._store import TrackingStore, TrackingStoreError

Record = dict[str, tp.Any]
_OptStr = str | None
_OptInt = int | None
_OptStore = TrackingStore | None
_Scope = tuple[str, ...]
_Conn = sqlite3.Connection
_VALID_VIS = frozenset(("private", "shared", "team"))
_MAX_I64 = 2**63 - 1
_MIN_I64 = -(2**63)
_DROP_KEYS = ("keys", "rate", "invalid", "queue")
_DIGITS = re.compile(r"(\d+)")
_ID = re.compile(r"a([0-9]+)-r([0-9]+)-([0-9a-f]{12})-([0-9]+)-([0-9]+)")
_HIST_META = tuple("step attempt n under over nonfinite min max mean std".split())
_META_COLS = ("attempt", "rank", "writer", "seq", "line")
_SCOPE_WHERE = "s.org = ? AND s.project = ? AND s.run = ?"
_RICH_COLS = "attempt, rank, writer, seq, line, stream, replayed"
_ORDER = "t DESC, attempt DESC, seq DESC, line DESC, writer DESC, rank DESC"
_TOOLS_RE = re.compile(r"<tools>[\s\S]*?</tools>", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_USER_PATTERNS = (
    re.compile(r"<\|im_start\|>user[ \t]*\n?([\s\S]*?)(?:<\|im_end\|>|$)"),
    re.compile(r"<\|start_header_id\|>user<\|end_header_id\|>\s*([\s\S]*?)(?:<\|eot_id\|>|$)"),
    re.compile(r"<start_of_turn>user[ \t]*\n?([\s\S]*?)(?:<end_of_turn>|$)"),
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS histogram_records (segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    metric TEXT NOT NULL, step INTEGER NOT NULL, t REAL NOT NULL, axes TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(segment, line));
CREATE INDEX IF NOT EXISTS histogram_metric ON histogram_records(metric, segment, step);
CREATE TABLE IF NOT EXISTS episode_records (segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    step INTEGER, t REAL NOT NULL, axes TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(segment, line));
CREATE TABLE IF NOT EXISTS content_records (segment TEXT NOT NULL REFERENCES segments(segment), line INTEGER NOT NULL,
    step INTEGER, t REAL NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(segment, line));
CREATE TABLE IF NOT EXISTS content_summaries (segment TEXT NOT NULL, line INTEGER NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(segment, line), FOREIGN KEY(segment, line) REFERENCES content_records(segment, line) ON DELETE CASCADE);
CREATE TRIGGER IF NOT EXISTS invalidate_content_summary AFTER UPDATE ON content_records
    BEGIN DELETE FROM content_summaries WHERE segment=OLD.segment AND line=OLD.line; END;
"""

_CTE = (
    "WITH scoped AS (SELECT * FROM segments WHERE org=? AND project=? AND run=? AND error IS NULL), "
    "frontiers AS (SELECT s.attempt, MIN(r.step) frontier FROM ("
    "SELECT segment, step FROM episode_records UNION ALL SELECT segment, step FROM content_records"
    ") r JOIN scoped s USING(segment) GROUP BY s.attempt), "
    "later AS (SELECT attempt, MIN(frontier) OVER ("
    "ORDER BY attempt DESC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) frontier FROM frontiers), "
    "records AS (SELECT r.*, q.payload summary, s.attempt, s.rank, s.writer, s.seq, s.stream, "
    "COALESCE(r.step >= later.frontier, 0) replayed FROM content_records r JOIN scoped s USING(segment) "
    "JOIN content_summaries q USING(segment, line) LEFT JOIN later USING(attempt)) "
)
_EP_CTE = (
    _CTE + ", ep AS (SELECT e.*, s.attempt, s.rank, s.writer, s.seq, COALESCE(e.step >= later.frontier, 0) replayed "
    "FROM episode_records e JOIN scoped s USING(segment) LEFT JOIN later USING(attempt)) "
)


class BlobIntegrityError(RuntimeError):
    """The stored bytes do not match their content-addressed identity or size cap."""


def metric(v: object) -> str:
    ensure(isinstance(v, str) and bool(_METRIC_RE.fullmatch(v)), "invalid metric or axis name")
    return tp.cast(str, v)


def finite(v: object) -> float:
    ensure(not isinstance(v, bool) and isinstance(v, int | float) and math.isfinite(fv := float(v)), "expected finite")
    return fv


def integer(v: object, *, minimum: _OptInt = None, maximum: _OptInt = None) -> int:
    ensure(not isinstance(v, bool) and isinstance(v, int), "expected an integer")
    iv = tp.cast(int, v)
    ensure((minimum is None or iv >= minimum) and (maximum is None or iv <= maximum), "integer outside range")
    return iv


def text(v: object, maximum: _OptInt = None, *, required: bool = False) -> _OptStr:
    if v is None:
        ensure(not required, "invalid text field")
        return None
    ensure(isinstance(v, str) and (maximum is None or len(v) <= maximum), "invalid text field")
    s = tp.cast(str, v)
    s.encode("utf-8")
    return s


def axes(v: object) -> dict[str, float]:
    ensure(isinstance(v, dict), "axes must be an object")
    return {metric(k): finite(val) for k, val in tp.cast(dict[object, object], v).items()}


def encoded(v: object) -> float | str:
    if isinstance(v, str):
        decode_value(v)
        return v
    return finite(v)


def blob_ref(v: object) -> Record:
    ensure(isinstance(v, dict) and {"sha256", "content_type", "bytes"}.issubset(v), "incomplete blob reference")
    d = tp.cast(dict[str, tp.Any], v)
    ensure(isinstance(ct := d["content_type"], str) and ct in MEDIA_TYPES, "unsupported media content type")
    sz = integer(d["bytes"], minimum=0, maximum=MAX_BLOB_BYTES)
    return {"sha256": validate_sha256(d["sha256"]), "content_type": ct, "bytes": sz}


def _enc_map(v: object, *, limit: _OptInt = None) -> dict[str, float | str]:
    ensure(isinstance(v, dict) and (limit is None or len(v) <= limit), "invalid metric mapping")
    return {metric(k): encoded(val) for k, val in tp.cast(dict[object, object], v).items()}


def _check_list(v: object, msg: str, *, lo: int = 0, hi: _OptInt = None, exact: _OptInt = None) -> list[tp.Any]:
    ensure(
        isinstance(v, list) and len(v) >= lo and (hi is None or len(v) <= hi) and (exact is None or len(v) == exact), msg
    )
    return tp.cast(list[tp.Any], v)


def _opt(fn: tp.Callable[[object], tp.Any]) -> tp.Callable[[object], tp.Any]:
    return lambda v: None if v is None else fn(v)


def _kind_or_bool(v: object, *, is_bool: bool = False) -> tp.Any:
    ensure(v is None or isinstance(v, bool) if is_bool else v in EPISODE_KINDS, "invalid field")
    return v


_OPT_INT = _opt(integer)
_OPT_STEP = _opt(partial(integer, minimum=0, maximum=_MAX_I64))
_TYPES: dict[str, tp.Callable[[object], tp.Any]] = {"metric": metric, "finite": finite, "opt_finite": _opt(finite)}
_TYPES |= {"encoded": encoded, "axes": axes, "kind": _kind_or_bool, "opt_bool": partial(_kind_or_bool, is_bool=True)}
_TYPES |= {"blob": blob_ref, "opt_blob": _opt(blob_ref), "opt_text": text, "enc_map": _enc_map}
_TYPES |= {"extra": partial(_enc_map, limit=32), "uint": partial(integer, minimum=0)}
_TYPES |= {"step": partial(integer, minimum=0, maximum=_MAX_I64), "roll_len": partial(integer, minimum=1, maximum=10000)}
_TYPES |= {"opt_int": _OPT_INT, "opt_uint": _opt(partial(integer, minimum=0))}
_TYPES["opt_step"] = _opt(partial(integer, minimum=_MIN_I64, maximum=_MAX_I64))
_TYPES |= {f"t{n}": partial(text, maximum=n) for n in (64, 128, 256, 1024)}
_TYPES |= {f"r{n}": partial(text, maximum=n, required=True) for n in (128, 32768)}


def _schema(spec: str) -> tuple[tuple[str, tp.Callable[[object], tp.Any]], ...]:
    return tuple((k, _TYPES[t]) for item in spec.split() for k, t in (item.split(":"),))


def _parse(
    rec: object, spec: tuple[tuple[str, tp.Callable[[object], tp.Any]], ...], msg: str = "incomplete record"
) -> Record:
    ensure(isinstance(rec, dict) and all(k in rec for k, _ in spec), msg)
    d = tp.cast(dict[str, tp.Any], rec)
    return {k: fn(d[k]) for k, fn in spec}


_HIST_SPEC = _schema(
    "key:metric step:step t:finite n:uint under:uint over:uint nonfinite:uint "
    "min:opt_finite max:opt_finite mean:opt_finite std:opt_finite"
)
_EP_SPEC = _schema(
    "t:finite step:opt_step ret:encoded kind:kind success:opt_bool length:opt_int seed:opt_int "
    "policy_version:opt_uint learner_version:opt_uint actor:t64 env:t128 checkpoint:t256 x:axes extra:extra"
)
_ROLL_SPEC = _schema(
    "episode_id:r128 actor:t64 env:t128 kind:kind policy_version:opt_uint "
    "length:roll_len ret:opt_finite video:opt_blob fps:opt_finite x:axes"
)
_RESP_SPEC = _schema(
    "text:r32768 rewards:enc_map reward:encoded advantage:encoded tokens:opt_uint kl:opt_finite truncated:opt_bool"
)
_COMP_SPEC = _schema("group:r128 prompt:r32768 answer:opt_text policy_version:opt_uint")
_MEDIA_SPEC = _schema("key:metric blob:blob caption:t1024")


def validate_meta(record: dict[str, object]) -> dict[str, tp.Any] | None:
    t = finite(record.get("t"))
    op = record.get("op")
    ensure(isinstance(op, str), "metadata operation must be a string")
    if op not in META_OPS:
        return None
    if op == "start":
        ensure(record.get("fmt", FORMAT_VERSION) == FORMAT_VERSION, "unsupported format version")
        ids = ("name", "group", "workload_id", "owner", "experiment")
        ensure(all(record.get(f) is None or isinstance(record[f], str) for f in ids), "invalid identity")
        vis = record.get("visibility")
        tags = record.get("tags")
        ensure(vis is None or (isinstance(vis, str) and vis in _VALID_VIS), "invalid visibility")
        ensure("tags" not in record or (isinstance(tags, list) and all(isinstance(x, str) for x in tags)), "bad tags")
    elif op in {"config", "summary"}:
        ensure(isinstance(record.get(op), dict), f"{op} must be an object")
    elif op == "finish":
        ensure(record.get("status") in FINISH_STATUSES, "invalid terminal run status")
    elif op == "stats":
        ensure(isinstance(drops := record.get("dropped"), dict), "dropped stats must be an object")
        for v in (
            record.get("records"),
            record.get("spilled"),
            *(tp.cast(dict[str, object], drops).get(k, 0) for k in _DROP_KEYS),
        ):
            integer(v, minimum=0, maximum=_MAX_I64)
    encode_json(record).encode("utf-8")
    return {**record, "t": t}


def validate_histogram(record: dict[str, object]) -> dict[str, tp.Any]:
    ensure("counts" in record and "edges" in record, "incomplete histogram record")
    out = _parse(record, _HIST_SPEC, "incomplete histogram record")
    counts = [integer(v, minimum=0) for v in _check_list(record["counts"], "bad bins", lo=1, hi=MAX_HIST_BINS)]
    edges = [finite(v) for v in _check_list(record["edges"], "edges/counts mismatch", exact=len(counts) + 1)]
    ensure(all(a < b for a, b in pairwise(edges)) and out["n"] == sum(counts), "bad histogram edges or sum")
    ensure(
        (out["std"] is None or out["std"] >= 0) and (None in (out["min"], out["max"]) or out["min"] <= out["max"]),
        "bad stats",
    )
    return {**out, "edges": edges, "counts": counts, "x": axes(record.get("x", {}))}


def validate_episode(record: dict[str, object]) -> dict[str, tp.Any]:
    return _parse(record, _EP_SPEC, "incomplete episode record")


def _rollout(rec: Record) -> Record:
    ensure("tracks" in rec, "incomplete tracking record")
    out = _parse(rec, _ROLL_SPEC)
    ensure(out["fps"] is None or out["fps"] > 0, "fps must be positive")
    ln = out["length"]
    tracks = rec["tracks"]
    ensure(isinstance(tracks, dict) and len(tracks) <= 32, "rollout tracks must be an object <= 32")
    norm_t = {}
    for n, vs in tracks.items():
        norm_t[metric(n)] = [encoded(v) if v is not None else None for v in _check_list(vs, "track len", exact=ln)]
    ra = rec.get("actions")
    rn = rec.get("action_names")
    acts = None if ra is None else [_OPT_INT(v) for v in _check_list(ra, "action len mismatch", exact=ln)]
    names = None if rn is None else [text(v, required=True) for v in _check_list(rn, "bad action names", hi=256)]
    return {**out, "tracks": norm_t, "actions": acts, "action_names": names}


def _completion(rec: Record) -> Record:
    ensure("responses" in rec, "incomplete tracking record")
    out = _parse(rec, _COMP_SPEC)
    resps = _check_list(rec["responses"], "completion groups require 1..64 responses", lo=1, hi=64)
    return {**out, "responses": [_parse(r, _RESP_SPEC, "bad response") for r in resps]}


def _cell(v: object) -> tp.Any:
    if isinstance(v, dict):
        return blob_ref(v)
    if v is None or isinstance(v, bool | int):
        return v
    return text(v, 4096, required=True) if isinstance(v, str) else finite(v)


def _table(rec: Record) -> Record:
    ensure({"key", "columns", "rows"}.issubset(rec), "incomplete tracking record")
    cols = [text(c, 128, required=True) for c in _check_list(rec["columns"], "1..64 columns", lo=1, hi=64)]
    ensure(all(cols) and len(set(cols)) == len(cols), "columns must be unique non-empty strings")
    rows = _check_list(rec["rows"], "at most 1000 rows", hi=1000)
    norm = [[_cell(v) for v in _check_list(r, "row width mismatch", exact=len(cols))] for r in rows]
    return {"key": metric(rec["key"]), "columns": cols, "rows": norm}


_RICH = {"rollouts": _rollout, "completions": _completion, "tables": _table, "media": partial(_parse, spec=_MEDIA_SPEC)}


def validate_rich_record(stream: str, record: Record) -> Record:
    ensure("t" in record and "step" in record, "incomplete tracking record")
    return {"t": finite(record["t"]), "step": _OPT_STEP(record["step"]), **_RICH[stream](record)}


def _safe_fin(fn: tp.Callable[[], float]) -> float | None:
    try:
        return res if math.isfinite(res := fn()) else None
    except OverflowError:
        return None


def mean(values: tp.Sequence[float | int]) -> float | None:
    if not (n := len(values)):
        return None
    if (res := _safe_fin(lambda: math.fsum(values) / n)) is not None:
        return res
    if (sc := max(abs(v) for v in values)) == 0:
        return 0.0
    norm = math.fsum(v / sc for v in values) / n
    if norm and (res := _safe_fin(lambda: sc * norm)) is not None:
        return res
    return _safe_fin(lambda: float(statistics.mean(values)))


def population_std(values: tp.Sequence[float | int]) -> float | None:
    if not values:
        return None
    if (sc := max(abs(v) for v in values)) == 0:
        return 0.0
    norm = [v / sc for v in values]
    avg = tp.cast(float, mean(norm))
    return _safe_fin(lambda: sc * math.sqrt(tp.cast(float, mean([(v - avg) ** 2 for v in norm]))))


def percentile(values: tp.Sequence[float | int], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    frac = pos - lo
    left = ordered[lo]
    right = ordered[min(lo + 1, len(ordered) - 1)]
    if (sc := max(abs(left), abs(right))) == 0:
        return 0.0
    return _safe_fin(lambda: sc * math.fsum((left / sc * (1 - frac), right / sc * frac)))


def _finite(values: tp.Iterable[tp.Any]) -> list[float | int]:
    isf = math.isfinite
    return [v for v in values if (type(v) is int) or (isinstance(v, float) and isf(v))]


def _success(rows: tp.Sequence[Record]) -> float | None:
    return mean([int(r["success"]) for r in rows if r["success"] is not None])


def _nat_key(v: _OptStr) -> tuple[tp.Any, ...]:
    if v is None:
        return (1, (), "")
    return (0, tuple((1, int(p)) if p.isdecimal() else (0, p) for p in _DIGITS.split(v)), v)


def _axis(row: Record, x: str) -> float | int | None:
    return row["step"] if x == "step" else (row["t"] if x == "time" else row["x"].get(x))


def _ep_ord(r: Record) -> tuple[tp.Any, ...]:
    return (r["t"], r["attempt"], r["seq"], r["line"], r["writer"], r["rank"])


def _lags(rows: tp.Iterable[Record]) -> list[int]:
    return [
        r["learner_version"] - r["policy_version"]
        for r in rows
        if None not in (r["policy_version"], r["learner_version"])
    ]


def _histogram_grid(columns: list[Record], bins: int) -> tuple[list[float], list[Record]]:
    if not columns:
        return [], []
    lo = min(r["edges"][0] for r in columns)
    hi = max(r["edges"][-1] for r in columns)
    lo, hi = (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)
    grid = [math.fsum((lo * (1 - i / bins), hi * (i / bins))) for i in range(bins + 1)]
    out = []
    for row in columns:
        counts = [0.0] * bins
        for left, right, count in zip(row["edges"], row["edges"][1:], row["counts"], strict=False):
            if count:
                sc = max(abs(left), abs(right), 1.0)
                w = right / sc - left / sc
                for i in range(max(0, bisect_right(grid, left) - 1), min(bins, bisect_left(grid, right))):
                    if (ov := min(right, grid[i + 1]) / sc - max(left, grid[i]) / sc) > 0:
                        counts[i] += count * (ov / w)
        out.append({**{k: row[k] for k in _HIST_META}, "x": row["display_x"], "counts": counts})
    return grid, out


def _curve_buckets(rows: list[Record], *, metric_name: str, x: str, points: int) -> list[Record]:
    ordered = sorted([(v, r) for r in rows if (v := _axis(r, x)) is not None], key=lambda p: (p[0], *_ep_ord(p[1])))
    n = len(ordered)
    b = min(points, len(ordered))
    field = "ret" if metric_name == "return" else "length"
    buckets = []
    for i in range(b):
        sel = ordered[i * n // b : (i + 1) * n // b]
        recs = [r for _, r in sel]
        xs = [v for v, _ in sel]
        vals = _finite(r[field] for r in recs)
        lo, hi = (min(vals), max(vals)) if vals else (None, None)
        item: Record = {"x": mean(xs), "x_min": min(xs), "x_max": max(xs), "count": len(recs)}
        item.update(mean=mean(vals), min=lo, max=hi, success_rate=_success(recs))
        item.update({f"p{q}": percentile(vals, q / 100) for q in (5, 25, 50, 75, 95)})
        buckets.append(item)
    return buckets


def _eval_groups(rows: list[Record]) -> list[Record]:
    groups: dict[tuple[str, tp.Any], list[Record]] = {}
    for r in rows:
        if r["kind"] == "eval":
            f = next((k for k in ("checkpoint", "policy_version") if r[k] is not None), "step")
            groups.setdefault((f, r[f]), []).append(r)
    result = []
    for eps in groups.values():
        first = min(eps, key=_ep_ord)
        vals = _finite(r["ret"] for r in eps)
        lo, hi = (min(vals), max(vals)) if vals else (None, None)
        item = {f: first[f] for f in ("checkpoint", "policy_version", "step")}
        item.update(count=len(eps), mean_return=mean(vals), std_return=population_std(vals), min_return=lo)
        item.update(max_return=hi, success_rate=_success(eps), mean_length=mean(_finite(r["length"] for r in eps)))
        item.update(first_t=first["t"], best=False)
        result.append(item)
    result.sort(key=lambda r: tuple((r[f] is not None, r[f]) for f in ("step", "policy_version", "checkpoint")))
    if result:
        min(result, key=lambda r: (r["mean_return"] is None, -(r["mean_return"] or 0), r["first_t"]))["best"] = True
    return result


def _breakdown(rows: list[Record], *, kind: str, last: int) -> Record:
    actors: dict[_OptStr, list[Record]] = {}
    envs: dict[_OptStr, list[Record]] = {}
    for r in rows:
        if r["kind"] == kind:
            actors.setdefault(r["actor"], []).append(r)
            envs.setdefault(r["env"], []).append(r)
    a_res = []
    e_res = []
    for actor in sorted(actors, key=_nat_key):
        ar = actors[actor]
        win = sorted(ar, key=_ep_ord)[-last:]
        vals = _finite(r["ret"] for r in win)
        latest = win[-1]
        lags = _lags(win)
        lret = latest["ret"] if isinstance(latest["ret"], int | float) else None
        item: Record = {"actor": actor, "count": len(ar), "window": len(win), "mean_return": mean(vals)}
        item.update(
            p50_return=percentile(vals, 0.5), last_return=lret, mean_length=mean(_finite(r["length"] for r in win))
        )
        item.update(success_rate=_success(win), mean_lag=mean(lags), max_lag=max(lags) if lags else None)
        item["last_t"] = latest["t"]
        a_res.append(item)
    for env in sorted(envs, key=_nat_key):
        er = envs[env]
        mr = mean(_finite(r["ret"] for r in er))
        e_res.append({"env": env, "count": len(er), "mean_return": mr, "success_rate": _success(er)})
    lags = _lags(r for r in rows if r["kind"] == "train")
    lag_r: Record = {"counts": [lags.count(i) for i in range(16)], "over": sum(lg >= 16 for lg in lags)}
    lag_r.update(negative=sum(lg < 0 for lg in lags), count=len(lags), p50=percentile(lags, 0.5))
    lag_r.update(p95=percentile(lags, 0.95), max=max(lags) if lags else None)
    return {"actors": a_res, "envs": e_res, "lag": lag_r, "evals": _eval_groups(rows)}


def exists(db: _Conn, scope: _Scope) -> bool:
    q = "SELECT 1 FROM segments WHERE org = ? AND project = ? AND run = ? LIMIT 1"
    return db.execute(q, scope).fetchone() is not None


def _validate_id(value: str) -> str:
    ensure((m := _ID.fullmatch(value)) is not None, "invalid tracking record id")
    att, rank, writer, seq, line = tp.cast(re.Match[str], m).groups()
    nm = SegmentName(int(att), int(rank), writer, int(seq))
    integer(int(line), minimum=0)
    ensure(value == f"a{nm.attempt}-r{nm.rank}-{writer}-{nm.seq}-{int(line)}", "non-canonical tracking record id")
    return value


def _check_ep(kind: _OptStr, actor: _OptStr = None, env: _OptStr = None) -> None:
    ensure(kind is None or kind in ("train", "eval"), "invalid episode kind")
    text(actor, 64)
    text(env, 128)


def _check_page(limit: int, offset: int, maximum: int, include_replayed: bool = False) -> None:
    integer(limit, minimum=1, maximum=maximum)
    integer(offset, minimum=0)
    ensure(isinstance(include_replayed, bool), "include_replayed must be boolean")


def _rselect(
    db: _Conn, sc: _Scope, proj: str, where: str = "1", params: tuple[tp.Any, ...] = (), tail: str = ""
) -> sqlite3.Cursor:
    return db.execute(f"{_CTE}SELECT {proj} FROM records WHERE {where} {tail}", (*sc, *params))


def _rdecode(row: sqlite3.Row, *, summary: bool = False) -> Record:
    rec = json.loads(row["summary" if summary else "payload"])
    rec.update({k: row[k] for k in _META_COLS}, replayed=bool(row["replayed"]), _stream=row["stream"])
    rec["id"] = f"a{row['attempt']}-r{row['rank']}-{row['writer']}-{row['seq']}-{row['line']}"
    return rec


def _rpage(
    ctx: tuple[_Conn, _Scope],
    stream: str,
    where: str,
    params: tuple[tp.Any, ...],
    page: tuple[int, int],
    *,
    summary: bool = False,
    order: str = _ORDER,
) -> tuple[list[Record], int]:
    db, sc = ctx
    cond = f"stream = ? AND {where}"
    args = (stream, *params)
    total = _rselect(db, sc, "COUNT(*)", cond, args).fetchone()[0]
    col = "summary" if summary else "payload"
    p = (*args, page[0], min(page[1], _MAX_I64))
    rows = _rselect(db, sc, f"{col}, {_RICH_COLS}", cond, p, f"ORDER BY {order} LIMIT ? OFFSET ?")
    return [_rdecode(r, summary=summary) for r in rows], total


def _rdetail(db: _Conn, sc: _Scope, stream: str, identity: str) -> Record | None:
    att, rank, writer, seq, line = identity.split("-")
    if int(line) > _MAX_I64:
        return None
    w = "stream = ? AND attempt = ? AND rank = ? AND writer = ? AND seq = ? AND line = ?"
    args = (stream, int(att[1:]), int(rank[1:]), writer, int(seq), int(line))
    row = _rselect(db, sc, f"payload, {_RICH_COLS}", w, args, "LIMIT 1").fetchone()
    return _rdecode(row) if row is not None else None


def episode_rows(db: _Conn, scope: _Scope) -> list[Record]:
    rows = db.execute(_EP_CTE + "SELECT * FROM ep ORDER BY attempt, seq, line, writer, rank", scope).fetchall()
    return [{**json.loads(r["payload"]), **{k: r[k] for k in _META_COLS}, "replayed": bool(r["replayed"])} for r in rows]


def detail_fields(db: _Conn, scope: _Scope) -> Record:
    sql = (
        f"SELECT 1 FROM content_records JOIN segments s USING(segment) WHERE {_SCOPE_WHERE} AND s.error IS NULL LIMIT 1"
    )
    if db.execute(sql, scope).fetchone() is None:
        return {"rollouts": 0, "completion_groups": 0, "table_keys": [], "media_keys": []}
    counts = {"rollouts": 0, "completions": 0}
    keys = {"tables": set(), "media": set()}
    proj = "stream, CASE WHEN stream IN ('tables', 'media') THEN json_extract(summary, '$.key') END name, COUNT(*)"
    for stream, name, cnt in _rselect(db, scope, proj, "NOT replayed", tail="GROUP BY stream, name"):
        if stream in counts:
            counts[stream] += cnt
        elif stream in keys and name is not None:
            keys[stream].add(name)
    out = {"rollouts": counts["rollouts"], "completion_groups": counts["completions"]}
    return {**out, "table_keys": sorted(keys["tables"]), "media_keys": sorted(keys["media"])}


def _unavail(ref: Record | None) -> Record | None:
    return None if ref is None else {**ref, "available": False}


def _strip(row: Record, drop: set[str]) -> Record:
    return {k: v for k, v in row.items() if k not in drop}


def _token_mean(responses: tp.Sequence[Record]) -> float | None:
    try:
        return mean([r["tokens"] for r in responses if r["tokens"] is not None])
    except OverflowError:
        return None


def extract_prompt_preview(prompt: str, *, max_len: int = 240) -> str:
    """Return a concise single-line preview of the user problem, skipping system/tool boilerplate."""
    if not isinstance(prompt, str) or not prompt:
        return ""
    cand: _OptStr = None
    if (s := prompt.strip()).startswith(("[", "{")):
        try:
            p = json.loads(s)
        except ValueError:
            p = None
        if isinstance(p, dict) and isinstance(p.get("messages"), list):
            msgs: tp.Any = p["messages"]
        else:
            msgs = p if isinstance(p, list) else None
        for item in msgs or ():
            if isinstance(item, dict) and str(item.get("role", "")).strip().lower() == "user":
                if isinstance(c := item.get("content"), str) and c.strip():
                    cand = c
                elif isinstance(c, list):
                    pts = [t for pt in c if isinstance(pt, dict) and isinstance(t := pt.get("text"), str) and t.strip()]
                    cand = "\n".join(pts) if pts else cand
    if cand is None:
        cand = next((m[-1] for pat in _USER_PATTERNS if (m := pat.findall(prompt))), None)
    if cand is None:
        lines = prompt.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if len(lines) >= 3 and lines[0].strip().lower() in {"system", "developer", "user"}:
            bounds = []
            in_tools = False
            in_fence = False
            roles = {"system", "developer", "user", "assistant", "tool"}
            for idx, line in enumerate(lines):
                tr = line.strip()
                if tr.startswith(("```", "~~~")):
                    in_fence = not in_fence
                elif not in_fence:
                    low = tr.lower()
                    in_tools = True if "<tools>" in low else (False if "</tools>" in low else in_tools)
                    if "</tools>" not in low and not in_tools and tr in roles:
                        bounds.append((idx, tr))
            if len(bounds) >= 2:
                for i, (li, role) in enumerate(bounds):
                    if role == "user":
                        end = bounds[i + 1][0] if i + 1 < len(bounds) else len(lines)
                        cand = body if (body := "\n".join(lines[li + 1 : end]).strip()) else cand
    cleaned = _WS_RE.sub(" ", _TOOLS_RE.sub("", prompt) if cand is None else cand).strip()
    return cleaned if len(cleaned) <= max_len else cleaned[: max(0, max_len - 1)].rstrip() + "…"


def completion_summary(row: Record) -> Record:
    resps = row["responses"]
    rewards = _finite(r["reward"] for r in resps)
    std = population_std(rewards)
    out = {k: row[k] for k in ("id", "group", "step", "t", "attempt", "rank", "replayed")}
    out.update(prompt=row["prompt"][:300], prompt_preview=extract_prompt_preview(row["prompt"]), k=len(resps))
    out.update(mean_reward=mean(rewards), std_reward=std, pass_rate=mean([int(v > 0) for v in rewards]))
    out.update(zero_variance=std is not None and std < 1e-8, mean_tokens=_token_mean(resps))
    out["truncated"] = sum(r["truncated"] is True for r in resps)
    return out


def build_summary_json(stream: str, record: Record) -> str:
    if stream == "completions":
        summary = completion_summary({**record, "id": "", "attempt": 0, "rank": 0, "replayed": False})
        skeys = ("reward", "rewards", "tokens", "truncated")
        summary["_stats"] = [{k: r[k] for k in skeys} for r in record["responses"]]
        refs = []
    elif stream == "rollouts":
        summary = _strip(record, {"tracks", "actions"})
        summary["track_names"] = sorted(record["tracks"])
        refs = [record["video"]] if record["video"] is not None else []
    elif stream == "tables":
        summary = {"key": record["key"]}
        refs = [c for cells in record["rows"] for c in cells if isinstance(c, dict)]
    else:
        summary = record.copy()
        refs = [record["blob"]]
    summary["_refs"] = refs
    return encode_json(summary)


def populate_summaries(db: _Conn) -> None:
    q = (
        "SELECT c.segment, c.line, c.payload, s.stream FROM content_records c JOIN segments s USING(segment) "
        "LEFT JOIN content_summaries q USING(segment, line) WHERE q.segment IS NULL"
    )
    if rows := db.execute(q).fetchall():
        vals = [(r["segment"], r["line"], build_summary_json(r["stream"], json.loads(r["payload"]))) for r in rows]
        db.executemany("INSERT INTO content_summaries VALUES (?, ?, ?)", vals)


def annotate_availability(result: tp.Any, store: _OptStore, scope: _Scope) -> tp.Any:
    if store is None:
        return result
    prefix = "/".join(scope) + "/blobs/"
    keys = None

    def visit(val: tp.Any) -> tp.Any:
        nonlocal keys
        if isinstance(val, dict):
            if "available" in val and "sha256" in val:
                if keys is None:
                    try:
                        keys = set(store.list(prefix))
                    except (TrackingStoreError, FileNotFoundError):
                        keys = set()
                return {**val, "available": prefix + val["sha256"] in keys}
            return {k: visit(v) for k, v in val.items()}
        return [visit(v) for v in val] if isinstance(val, list) else val

    return visit(result)


_PUB_DROP = {"writer", "_stream", "seq", "line"}
_COMP_DROP = {"writer", "seq", "line", "_stream", "_refs", "_stats"}


class _RichQueryMixin:
    """Mixin implementing validated histogram, episode, rollout, completion, table, media, and blob queries."""

    _scoped_db: tp.Callable[[str, str, str], tp.Any]

    def histograms(
        self,
        org: str,
        project: str,
        run_id: str,
        key: str,
        x: str = "step",
        points: int = 200,
        bins: int = 64,
        rank: _OptInt = None,
    ) -> Record | None:
        metric(key)
        metric(x)
        integer(points, minimum=1, maximum=1000)
        integer(bins, minimum=1, maximum=256)
        if rank is not None:
            integer(rank, minimum=0, maximum=9999)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            db, sc = ctx
            if rank is None:
                q_r = f"SELECT MIN(s.rank) FROM histogram_records h JOIN segments s USING(segment) WHERE {_SCOPE_WHERE}"
                row = db.execute(q_r + " AND h.metric=?", (*sc, key)).fetchone()
                rank = row[0] if row[0] is not None else 0
            q = (
                f"SELECT h.payload, h.step, s.attempt FROM histogram_records h JOIN segments s USING(segment) "
                f"WHERE {_SCOPE_WHERE} AND h.metric=? AND s.rank=? ORDER BY s.attempt, s.seq, h.line, s.writer"
            )
            rows = db.execute(q, (*sc, key, rank)).fetchall()
        disp = {r["step"]: {**json.loads(r["payload"]), "attempt": r["attempt"]} for r in rows}
        cols = [{**r, "display_x": v} for _, r in sorted(disp.items()) if (v := _axis(r, x)) is not None]
        tot = len(cols)
        if tot > points:
            idx = [tot - 1] if points == 1 else sorted({round(i * (tot - 1) / (points - 1)) for i in range(points)})
            cols = [cols[i] for i in idx]
        edges, cols = _histogram_grid(cols, bins)
        out: Record = {"run_id": sc[2], "key": key, "rank": rank, "x": x, "edges": edges, "columns": cols}
        return {**out, "total": tot, "downsampled": tot > points}

    def episodes(
        self,
        org: str,
        project: str,
        run_id: str,
        kind: _OptStr = None,
        actor: _OptStr = None,
        env: _OptStr = None,
        limit: int = 100,
        offset: int = 0,
        include_replayed: bool = False,
    ) -> Record | None:
        _check_ep(kind, actor, env)
        _check_page(limit, offset, 1000, include_replayed)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            db, sc = ctx
            w = (
                "WHERE (? OR NOT replayed) AND (? IS NULL OR json_extract(payload, '$.kind') = ?) "
                "AND (? IS NULL OR json_extract(payload, '$.actor') = ?) "
                "AND (? IS NULL OR json_extract(payload, '$.env') = ?) "
            )
            p = (*sc, include_replayed, kind, kind, actor, actor, env, env)
            total = db.execute(_EP_CTE + "SELECT COUNT(*) FROM ep " + w, p).fetchone()[0]
            q = _EP_CTE + "SELECT * FROM ep " + w + f"ORDER BY {_ORDER} LIMIT ? OFFSET ?"
            rows = db.execute(q, (*p, limit, min(offset, _MAX_I64)))
            items = []
            for r in rows:
                d = json.loads(r["payload"])
                items.append({**d, "attempt": r["attempt"], "rank": r["rank"], "replayed": bool(r["replayed"])})
        return {"episodes": items, "total": total}

    def episode_curve(
        self,
        org: str,
        project: str,
        run_id: str,
        metric: str = "return",
        kind: str = "train",
        x: str = "step",
        points: int = 200,
        env: _OptStr = None,
        actor: _OptStr = None,
    ) -> Record | None:
        _check_ep(kind, actor, env)
        ensure(kind is not None and metric in ("return", "length"), "invalid episode curve metric or kind")
        globals()["metric"](x)
        integer(points, minimum=1, maximum=2000)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            all_rows = episode_rows(*ctx)
            sc = ctx[1]
        rows = [r for r in all_rows if r["kind"] == kind]
        rows = [r for r in rows if (actor is None or r["actor"] == actor) and (env is None or r["env"] == env)]
        vis = [r for r in rows if not r["replayed"] and _axis(r, x) is not None]
        field = "ret" if metric == "return" else "length"
        out: Record = {"run_id": sc[2], "metric": metric, "kind": kind, "x": x, "total": len(vis)}
        out["buckets"] = _curve_buckets(vis, metric_name=metric, x=x, points=points)
        out["nonfinite"] = sum(isinstance(r[field], str) for r in vis)
        out["replayed_excluded"] = sum(r["replayed"] for r in rows)
        return out

    def episode_breakdown(
        self, org: str, project: str, run_id: str, kind: str = "train", last: int = 200
    ) -> Record | None:
        _check_ep(kind)
        ensure(kind is not None, "episode breakdown kind is required")
        integer(last, minimum=1, maximum=5000)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            rows = episode_rows(*ctx)
        res = _breakdown([r for r in rows if not r["replayed"]], kind=kind, last=last)
        return {**res, "replayed_excluded": sum(r["replayed"] for r in rows)}

    def rollouts(
        self,
        org: str,
        project: str,
        run_id: str,
        kind: _OptStr = None,
        actor: _OptStr = None,
        limit: int = 50,
        offset: int = 0,
        include_replayed: bool = False,
        *,
        store: _OptStore = None,
    ) -> Record | None:
        _check_ep(kind, actor)
        _check_page(limit, offset, 500, include_replayed)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            w = "(? OR NOT replayed) AND (? IS NULL OR json_extract(summary, '$.kind')=?)"
            w += " AND (? IS NULL OR json_extract(summary, '$.actor')=?)"
            args = (include_replayed, kind, kind, actor, actor)
            sel, total = _rpage(ctx, "rollouts", w, args, (limit, offset), summary=True)
            sc = ctx[1]
        items = [{**_strip(r, {"writer", "_stream", "_refs"}), "video": _unavail(r["video"])} for r in sel]
        return annotate_availability({"rollouts": items, "total": total}, store, sc)

    def _fetch_detail(self, org: str, project: str, run_id: str, stream: str, rec_id: str) -> tuple[tp.Any, ...]:
        _validate_id(rec_id)
        with self._scoped_db(org, project, run_id) as ctx:
            return () if ctx is None or (row := _rdetail(*ctx, stream, rec_id)) is None else (row, ctx[1])

    def rollout_detail(
        self, org: str, project: str, run_id: str, rollout_id: str, *, store: _OptStore = None
    ) -> Record | None:
        if not (res := self._fetch_detail(org, project, run_id, "rollouts", rollout_id)):
            return None
        row, sc = res
        return annotate_availability({**_strip(row, _PUB_DROP), "video": _unavail(row["video"])}, store, sc)

    def completions(
        self,
        org: str,
        project: str,
        run_id: str,
        step: _OptInt = None,
        limit: int = 50,
        offset: int = 0,
        sort: str = "recent",
        include_replayed: bool = False,
    ) -> Record | None:
        if step is not None:
            integer(step, minimum=0, maximum=_MAX_I64)
        ensure(sort in ("recent", "zero_variance", "reward"), "invalid completion sort")
        _check_page(limit, offset, 500, include_replayed)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            db, sc = ctx
            expr = "json_extract(summary, '$.mean_reward')"
            if sort == "zero_variance":
                order = f"json_extract(summary, '$.zero_variance') DESC, {_ORDER}"
            else:
                order = f"{expr} IS NULL, {expr} DESC, {_ORDER}" if sort == "reward" else _ORDER
            w = "(? OR NOT replayed) AND (? IS NULL OR step = ?)"
            sums, total = _rpage(
                ctx, "completions", w, (include_replayed, step, step), (limit, offset), summary=True, order=order
            )
            groups: list[Record] = []
            for row in sums:
                item = _strip(row, _COMP_DROP)
                if not item.get("prompt_preview"):
                    pw = "stream = 'completions' AND attempt = ? AND rank = ? AND writer = ? AND seq = ? AND line = ?"
                    pr = _rselect(
                        db, sc, "json_extract(payload, '$.prompt')", pw, tuple(row[k] for k in _META_COLS), "LIMIT 1"
                    ).fetchone()
                    raw_p = (pr[0] if pr and isinstance(pr[0], str) else "") or item.get("prompt", "")
                    item["prompt_preview"] = extract_prompt_preview(raw_p)
                groups.append(item)
            sw = "stream = 'completions' AND (? OR NOT replayed) AND step IS NOT NULL"
            steps = [
                r[0] for r in _rselect(db, sc, "DISTINCT step", sw, (include_replayed,), "ORDER BY step LIMIT 2000")
            ]
        return {"groups": groups, "total": total, "steps": steps}

    def completion_detail(self, org: str, project: str, run_id: str, completion_id: str) -> Record | None:
        res = self._fetch_detail(org, project, run_id, "completions", completion_id)
        return {**completion_summary(res[0]), **_strip(res[0], _PUB_DROP)} if res else None

    def completion_stats(self, org: str, project: str, run_id: str, points: int = 200) -> Record | None:
        integer(points, minimum=1, maximum=2000)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            by_step: dict[int, list[Record]] = {}
            w = "stream = 'completions' AND NOT replayed AND step IS NOT NULL"
            for sel in _rselect(*ctx, f"summary, {_RICH_COLS}", w):
                row = _rdecode(sel, summary=True)
                by_step.setdefault(row["step"], []).append(row)
        steps = sorted(by_step)
        n = len(steps)
        b = min(points, len(steps))
        buckets = []
        for i in range(b):
            chosen = steps[i * n // b : (i + 1) * n // b]
            groups = [r for st in chosen for r in by_step[st]]
            resps = [resp for r in groups for resp in r["_stats"]]
            comps = sorted({c for resp in resps for c in resp["rewards"]})
            trunc = mean([int(r["truncated"]) for r in resps if r["truncated"] is not None])
            item: Record = {"step": chosen[0], "groups": len(groups), "mean_tokens": _token_mean(resps)}
            item.update(mean_reward=mean(_finite(r["reward"] for r in resps)), truncated_frac=trunc)
            item.update(zero_variance_frac=mean([int(r["zero_variance"]) for r in groups]))
            item["components"] = {c: mean(_finite(r["rewards"].get(c) for r in resps)) for c in comps}
            buckets.append(item)
        return {"steps": buckets}

    def tables(
        self, org: str, project: str, run_id: str, key: _OptStr = None, step: _OptInt = None, *, store: _OptStore = None
    ) -> Record | None:
        if key is not None:
            metric(key)
        if step is not None:
            integer(step, minimum=0, maximum=_MAX_I64)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            db, sc = ctx
            w = "stream = 'tables' AND NOT replayed"
            if key is None:
                rows = _rselect(
                    db,
                    sc,
                    "json_extract(summary, '$.key') name, COUNT(*), MAX(step)",
                    w,
                    tail="GROUP BY name ORDER BY name",
                )
                return {"keys": [{"key": r[0], "count": r[1], "last_step": r[2]} for r in rows]}
            w += " AND json_extract(summary, '$.key') = ?"
            order = "step IS NOT NULL DESC, step DESC, attempt DESC, seq DESC, line DESC, writer DESC, rank DESC"
            sel, _ = _rpage(ctx, "tables", w + " AND (? IS NULL OR step = ?)", (key, step, step), (1, 0), order=order)
            if not sel:
                return None
            row = sel[0]
            steps = [
                r[0] for r in _rselect(db, sc, "DISTINCT step", w + " AND step IS NOT NULL", (key,), "ORDER BY step")
            ]
        out = {k: row[k] for k in ("key", "step", "t", "columns")}
        out["rows"] = [[_unavail(c) if isinstance(c, dict) else c for c in cells] for cells in row["rows"]]
        return annotate_availability({**out, "steps": steps}, store, sc)

    def media(
        self,
        org: str,
        project: str,
        run_id: str,
        key: _OptStr = None,
        limit: int = 100,
        offset: int = 0,
        *,
        store: _OptStore = None,
    ) -> Record | None:
        if key is not None:
            metric(key)
        _check_page(limit, offset, 1000)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            w = "NOT replayed AND (? IS NULL OR json_extract(summary, '$.key') = ?)"
            sel, total = _rpage(ctx, "media", w, (key, key), (limit, offset))
            sc = ctx[1]
        items = [{**{k: r[k] for k in ("key", "step", "t", "caption")}, "blob": _unavail(r["blob"])} for r in sel]
        return annotate_availability({"media": items, "total": total}, store, sc)

    def blob(
        self, org: str, project: str, run_id: str, digest: str, *, store: TrackingStore
    ) -> tuple[bytes, str] | None:
        validate_sha256(digest)
        with self._scoped_db(org, project, run_id) as ctx:
            if ctx is None:
                return None
            db, sc = ctx
            q = (
                f"SELECT json_extract(ref.value, '$.content_type'), json_extract(ref.value, '$.bytes') "
                f"FROM content_summaries q JOIN content_records c USING(segment, line) "
                f"JOIN segments s USING(segment), json_each(q.payload, '$._refs') ref "
                f"WHERE {_SCOPE_WHERE} AND s.error IS NULL AND json_extract(ref.value, '$.sha256') = ? "
                f"ORDER BY s.attempt, s.seq, c.line, s.writer, s.rank, s.stream LIMIT 1"
            )
            row = db.execute(q, (*sc, digest)).fetchone()
        if row is None or not isinstance(ctype := row[0], str) or ctype not in MEDIA_TYPES:
            return None
        ensure(isinstance(row[1], int) and 0 <= row[1] <= MAX_BLOB_BYTES, "blob integrity failed", BlobIntegrityError)
        key = f"{sc[0]}/{sc[1]}/{blob_key(sc[2], digest)}"
        try:
            data = b(key, MAX_BLOB_BYTES + 1) if callable(b := getattr(store, "get_bounded", None)) else store.get(key)
        except FileNotFoundError:
            return None
        ok = len(data) <= MAX_BLOB_BYTES and hashlib.sha256(data).hexdigest() == digest
        ensure(ok, "blob integrity failed", BlobIntegrityError)
        return data, ctype
