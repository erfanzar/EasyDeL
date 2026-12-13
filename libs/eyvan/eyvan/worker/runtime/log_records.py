# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Structured log records and DR-0002 cursor codec shared by every execution backend.

Intentionally imports no Eyvan package modules because the OCI runner stages it
beside the worker without installing the package.
"""

from __future__ import annotations

import base64
import json
import os
import re
import socket
import threading
import typing as tp
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from operator import attrgetter

LogStream = tp.Literal["stdout", "stderr", "unknown"]

_PRIORITY_STREAM: dict[object, LogStream] = {
    **{k: "stderr" for k in ("0", "1", "2", "3", "4", 0, 1, 2, 3, 4)},
    **{k: "stdout" for k in ("5", "6", "7", 5, 6, 7)},
}
_WIRE_STREAM: dict[object, LogStream] = {
    "stdout": "stdout",
    "stderr": "stderr",
    "unknown": "unknown",
    **_PRIORITY_STREAM,
}

LOG_ARCHIVE_MANIFEST_KEY, LOG_ARCHIVE_MANIFEST_VERSION, LOG_ARCHIVE_LEGACY_RANK_SCAN_LIMIT = "_eyvan_log_archive", 1, 64
LOG_CHUNK_HEADER_KEY, LOG_CHUNK_VERSION, INVALID_LOG_RANK = "_eyvan_log_chunk", 1, -1


@dataclass(frozen=True, slots=True)
class LogRecord:
    message: str
    stream: LogStream = "unknown"
    timestamp: datetime | None = None
    cursor: str = ""
    rank: int = 0
    pid: int | None = None
    host: str | None = None

    def as_json(self) -> dict[str, object]:
        return {
            "message": self.message,
            "stream": self.stream,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "cursor": self.cursor,
            "rank": self.rank,
            "pid": self.pid,
            "host": self.host,
        }


@dataclass(frozen=True, slots=True)
class LogPage:
    records: tuple[LogRecord, ...] = ()
    next_cursor: str = ""
    unavailable: bool = False
    detail: str = ""
    truncated_ranks: tuple[int, ...] = field(default_factory=tuple)


_LOG_CURSOR_PREFIX, _LOG_CURSOR_VERSION = "eyvan-log-v2.", 2
_LOG_CURSOR_MAX_BYTES, _LOG_CURSOR_MAX_ENTRIES, _LOG_CURSOR_MAX_VALUE_BYTES = 16 * 1024 * 1024, 10_000, 8 * 1024 * 1024
_LEGACY_RANK_PREFIX = re.compile(r"^[0-9]+=")
_CANONICAL_DECIMAL = re.compile(r"^(?:0|[1-9][0-9]*)$")
_LEGACY_NESTED_LEAF = re.compile(r"^(?:0|[1-9][0-9]*):")

CURSOR_KIND_WORKLOAD_LOG = "workload-log"
_KNOWN_CURSOR_KINDS = frozenset((CURSOR_KIND_WORKLOAD_LOG,))
CURSOR_MODE_LIVE, CURSOR_MODE_ARCHIVE = "live", "archive"
_KNOWN_CURSOR_MODES = frozenset((CURSOR_MODE_LIVE, CURSOR_MODE_ARCHIVE))
LOG_CURSOR_V2_EMISSION_ENV = "EYVAN_LOG_CURSOR_V2_EMISSION_ENABLED"
_TRUTHY = frozenset(("1", "true", "yes", "on"))

_STRICT_ENVELOPE_KEYS = frozenset("v kind attempt topology mode workload positions".split())
_STRICT_ENVELOPE_REQUIRED = frozenset("v kind attempt mode positions".split())
_STRICT_POSITION_KEYS = frozenset("rank cursor cell local".split())
_STRICT_POSITION_REQUIRED = frozenset(("rank", "cursor"))
_DRAFT_ENVELOPE_KEYS = frozenset(("version", "attempt", "cursors"))

CURSOR_MALFORMED = "cursor_malformed"
CURSOR_TOO_LARGE = "cursor_too_large"
CURSOR_LEAF_TOO_LARGE = "cursor_leaf_too_large"
CURSOR_TOO_MANY_POSITIONS = "cursor_too_many_positions"
CURSOR_DUPLICATE_KEY = "cursor_duplicate_key"
CURSOR_UNKNOWN_FIELD = "cursor_unknown_field"
CURSOR_MISSING_FIELD = "cursor_missing_field"
CURSOR_UNSUPPORTED_VERSION = "cursor_unsupported_version"
CURSOR_UNKNOWN_KIND = "cursor_unknown_kind"
CURSOR_UNKNOWN_MODE = "cursor_unknown_mode"
CURSOR_INVALID_ATTEMPT = "cursor_invalid_attempt"
CURSOR_INVALID_RANK = "cursor_invalid_rank"
CURSOR_DUPLICATE_RANK = "cursor_duplicate_rank"
CURSOR_INVALID_POSITION = "cursor_invalid_position"
CURSOR_RESET_REQUIRED = "cursor_reset_required"
CURSOR_ATTEMPT_CHANGED = "cursor_attempt_changed"
CURSOR_TOPOLOGY_CHANGED = "cursor_topology_changed"
CURSOR_KIND_MISMATCH = "cursor_kind_mismatch"
CURSOR_MODE_MISMATCH = "cursor_mode_mismatch"
CURSOR_WORKLOAD_MISMATCH = "cursor_workload_mismatch"
CURSOR_UNKNOWN_RANK = "cursor_unknown_rank"


@dataclass(frozen=True, slots=True)
class CursorPosition:
    rank: int
    cursor: str
    cell: str = ""
    local: int | None = None


@dataclass(frozen=True, slots=True)
class CursorContext:
    kind: str = CURSOR_KIND_WORKLOAD_LOG
    mode: str = CURSOR_MODE_LIVE
    attempt: int | None = None
    workload: str = ""
    topology: str = ""
    ranks: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class CursorFresh:
    pass


@dataclass(frozen=True, slots=True)
class CursorResume:
    positions: tuple[CursorPosition, ...] = ()
    attempt: int | None = None
    version: int = _LOG_CURSOR_VERSION
    bound: bool = False
    kind: str = ""
    mode: str = ""
    workload: str = ""
    topology: str = ""
    missing_ranks: tuple[int, ...] = ()

    @property
    def cursors(self) -> dict[int, str]:
        return {p.rank: p.cursor for p in self.positions}


@dataclass(frozen=True, slots=True)
class CursorInvalid:
    reason: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class CursorIncompatible:
    reason: str
    detail: str = ""


CursorOutcome = CursorFresh | CursorResume | CursorInvalid | CursorIncompatible


class _DuplicateCursorKey(ValueError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) == len(pairs):
        return result
    seen: set[str] = set()
    for key, _ in pairs:
        if key in seen:
            raise _DuplicateCursorKey(key)
        seen.add(key)
    return result


def _is_rank(value: object) -> bool:
    return (type(value) is int and value >= 0) or (isinstance(value, int) and not isinstance(value, bool) and value >= 0)


def _utf8_len(text: str) -> int | None:
    if text.isascii():
        return len(text)
    try:
        return len(text.encode("utf-8"))
    except UnicodeEncodeError:
        return None


def _leaf_too_large(cursor: str) -> bool:
    return (size := _utf8_len(cursor)) is None or size > _LOG_CURSOR_MAX_VALUE_BYTES


def _check_keys(doc: dict[str, object], allowed: frozenset[str], required: frozenset[str]) -> CursorInvalid | None:
    keys = doc.keys()
    if keys <= allowed and required <= keys:
        return None
    if not (keys <= allowed):
        return CursorInvalid(
            CURSOR_UNKNOWN_FIELD, f"log cursor carries unknown field(s): {', '.join(sorted(keys - allowed))}"
        )
    return CursorInvalid(CURSOR_MISSING_FIELD, f"log cursor is missing field(s): {', '.join(sorted(required - keys))}")


def _validate_rank_and_cursor(rank: object, cursor: object, seen: set[int]) -> CursorInvalid | None:
    if not _is_rank(rank):
        return CursorInvalid(CURSOR_INVALID_RANK, f"log cursor rank {rank!r} is not a non-negative integer")
    if rank in seen:
        return CursorInvalid(CURSOR_DUPLICATE_RANK, f"log cursor names rank {rank} twice")
    if not isinstance(cursor, str) or not cursor:
        return CursorInvalid(CURSOR_INVALID_POSITION, f"log cursor for rank {rank} is not a non-empty string")
    if _leaf_too_large(cursor):
        return CursorInvalid(CURSOR_LEAF_TOO_LARGE, f"log cursor for rank {rank} exceeds the leaf size limit")
    return None


def decode_log_cursor(value: str, *, expected: CursorContext | None = None) -> CursorOutcome:
    """Decode a log cursor into an explicit ``CursorOutcome`` without failing open."""
    return _decode_log_cursor(value, expected=expected, require_rank_witness=True)


def _decode_log_cursor(value: str, *, expected: CursorContext | None, require_rank_witness: bool) -> CursorOutcome:
    if not isinstance(value, str):
        return CursorInvalid(CURSOR_MALFORMED, "a log cursor must be a string")
    if not value:
        return CursorFresh()
    if (size := _utf8_len(value)) is None:
        return CursorInvalid(CURSOR_MALFORMED, "log cursor is not encodable as UTF-8")
    if size > _LOG_CURSOR_MAX_BYTES:
        return CursorInvalid(CURSOR_TOO_LARGE, "log cursor exceeds the size limit")
    outcome = (
        _decode_v2_log_cursor(value[len(_LOG_CURSOR_PREFIX) :])
        if value.startswith(_LOG_CURSOR_PREFIX)
        else _decode_v1_log_cursor(value, expected=expected, require_rank_witness=require_rank_witness)
    )
    return _bind(outcome, expected) if isinstance(outcome, CursorResume) else outcome


def _decode_v2_log_cursor(encoded: str) -> CursorOutcome:
    if len(encoded) > _LOG_CURSOR_MAX_BYTES - len(_LOG_CURSOR_PREFIX):
        return CursorInvalid(CURSOR_TOO_LARGE, "log cursor exceeds the size limit")
    try:
        rem = len(encoded) & 3
        raw = base64.b64decode(encoded if not rem else encoded + "=" * (4 - rem), altchars=b"-_", validate=True)
    except (ValueError, TypeError):
        return CursorInvalid(CURSOR_MALFORMED, "log cursor is not valid base64url")
    if len(raw) > _LOG_CURSOR_MAX_BYTES:
        return CursorInvalid(CURSOR_TOO_LARGE, "log cursor exceeds the size limit")
    try:
        doc = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except _DuplicateCursorKey as exc:
        return CursorInvalid(CURSOR_DUPLICATE_KEY, f"log cursor repeats the key {exc.args[0]!r}")
    except (ValueError, TypeError, UnicodeDecodeError, RecursionError):
        return CursorInvalid(CURSOR_MALFORMED, "log cursor does not contain a JSON document")
    if not isinstance(doc, dict):
        return CursorInvalid(CURSOR_MALFORMED, "log cursor document is not an object")
    strict, draft = "v" in doc, "version" in doc
    if strict and draft:
        return CursorInvalid(CURSOR_MALFORMED, "log cursor declares two schema versions at once")
    if not (strict or draft):
        return CursorInvalid(CURSOR_UNSUPPORTED_VERSION, "log cursor document declares no version")
    return _decode_v2_envelope(doc, bound=strict)


def _decode_v2_envelope(doc: dict[str, object], *, bound: bool) -> CursorOutcome:
    allowed, required = (
        (_STRICT_ENVELOPE_KEYS, _STRICT_ENVELOPE_REQUIRED) if bound else (_DRAFT_ENVELOPE_KEYS, _DRAFT_ENVELOPE_KEYS)
    )
    if (err := _check_keys(doc, allowed, required)) is not None:
        return err
    version = doc["v" if bound else "version"]
    if not (isinstance(version, int) and not isinstance(version, bool) and version == _LOG_CURSOR_VERSION):
        return CursorInvalid(CURSOR_UNSUPPORTED_VERSION, f"log cursor version {version!r} is not supported")
    if not _is_rank(attempt := doc["attempt"]):
        return CursorInvalid(CURSOR_INVALID_ATTEMPT, "log cursor attempt must be a non-negative integer")
    kind = mode = topology = workload = ""
    if bound:
        raw_kind, raw_mode = doc["kind"], doc["mode"]
        if not isinstance(raw_kind, str) or raw_kind not in _KNOWN_CURSOR_KINDS:
            return CursorInvalid(CURSOR_UNKNOWN_KIND, f"log cursor kind {raw_kind!r} is not a known journal kind")
        if not isinstance(raw_mode, str) or raw_mode not in _KNOWN_CURSOR_MODES:
            return CursorInvalid(CURSOR_UNKNOWN_MODE, f"log cursor mode {raw_mode!r} is not a known read mode")
        raw_topo, raw_wl = doc.get("topology", ""), doc.get("workload", "")
        if not isinstance(raw_topo, str) or not isinstance(raw_wl, str):
            return CursorInvalid(CURSOR_MALFORMED, "log cursor topology and workload must be strings")
        kind, mode, topology, workload = raw_kind, raw_mode, raw_topo, raw_wl
    entries = doc["positions" if bound else "cursors"]
    if not isinstance(entries, list):
        return CursorInvalid(CURSOR_MALFORMED, f"log cursor {'positions' if bound else 'entries'} must be a list")
    if len(entries) > _LOG_CURSOR_MAX_ENTRIES:
        return CursorInvalid(CURSOR_TOO_MANY_POSITIONS, "log cursor exceeds the entry limit")
    positions: list[CursorPosition] = []
    seen: set[int] = set()
    for entry in entries:
        if bound:
            if not isinstance(entry, dict):
                return CursorInvalid(CURSOR_INVALID_POSITION, "log cursor position is not an object")
            if (err := _check_keys(entry, _STRICT_POSITION_KEYS, _STRICT_POSITION_REQUIRED)) is not None:
                return err
            rank, cursor, cell, local = entry["rank"], entry["cursor"], entry.get("cell", ""), entry.get("local")
            if (err := _validate_rank_and_cursor(rank, cursor, seen)) is not None:
                return err
            if not isinstance(cell, str):
                return CursorInvalid(CURSOR_INVALID_POSITION, f"log cursor cell for rank {rank} is not a string")
            if local is not None and not _is_rank(local):
                return CursorInvalid(CURSOR_INVALID_RANK, f"log cursor local rank for rank {rank} is not valid")
            positions.append(
                CursorPosition(tp.cast(int, rank), tp.cast(str, cursor), cell, tp.cast("int | None", local))
            )
        else:
            if not isinstance(entry, list) or len(entry) != 2:
                return CursorInvalid(CURSOR_INVALID_POSITION, "log cursor entry is not a [rank, cursor] pair")
            rank, cursor = entry
            if (err := _validate_rank_and_cursor(rank, cursor, seen)) is not None:
                return err
            positions.append(CursorPosition(tp.cast(int, rank), tp.cast(str, cursor)))
        seen.add(tp.cast(int, rank))
    return CursorResume(
        tuple(positions), tp.cast(int, attempt), _LOG_CURSOR_VERSION, bound, kind, mode, workload, topology
    )


def _decode_v1_log_cursor(
    value: str, *, expected: CursorContext | None, require_rank_witness: bool = True
) -> CursorOutcome:
    attempt_text, sep, remainder = value.partition(":")
    if not sep:
        return CursorInvalid(CURSOR_MALFORMED, "log cursor carries no attempt")
    if not _CANONICAL_DECIMAL.match(attempt_text):
        return CursorInvalid(CURSOR_INVALID_ATTEMPT, f"log cursor attempt {attempt_text!r} is not a decimal integer")
    try:
        attempt = int(attempt_text)
    except ValueError:
        return CursorInvalid(CURSOR_INVALID_ATTEMPT, "log cursor attempt exceeds the decimal conversion limit")
    if not remainder:
        return CursorResume(attempt=attempt, version=1)
    if not _LEGACY_RANK_PREFIX.match(remainder):
        if _leaf_too_large(remainder):
            return CursorInvalid(CURSOR_LEAF_TOO_LARGE, "log cursor exceeds the leaf size limit")
        return CursorResume((CursorPosition(0, remainder),), attempt, 1)
    pieces = remainder.split("|")
    if len(pieces) > _LOG_CURSOR_MAX_ENTRIES:
        return CursorInvalid(CURSOR_TOO_MANY_POSITIONS, "log cursor exceeds the entry limit")
    positions: list[CursorPosition] = []
    seen: set[int] = set()
    for piece in pieces:
        rank_text, assigned, cursor = piece.partition("=")
        if not assigned or not cursor or not _CANONICAL_DECIMAL.match(rank_text):
            return CursorInvalid(CURSOR_RESET_REQUIRED, f"legacy log cursor piece {piece!r} is not rank=cursor")
        if _LEGACY_NESTED_LEAF.match(cursor) or cursor.startswith(_LOG_CURSOR_PREFIX):
            return CursorInvalid(CURSOR_RESET_REQUIRED, f"legacy log cursor nests a cursor at rank {rank_text}")
        if _leaf_too_large(cursor):
            return CursorInvalid(CURSOR_LEAF_TOO_LARGE, "log cursor exceeds the leaf size limit")
        try:
            rank = int(rank_text)
        except ValueError:
            return CursorInvalid(CURSOR_INVALID_RANK, "log cursor rank exceeds the decimal conversion limit")
        if rank in seen:
            return CursorInvalid(CURSOR_DUPLICATE_RANK, f"legacy log cursor names rank {rank} twice")
        seen.add(rank)
        positions.append(CursorPosition(rank, cursor))
    if len(positions) > 1:
        if expected is None or expected.ranks is None:
            if require_rank_witness:
                return CursorInvalid(
                    CURSOR_RESET_REQUIRED, "a multi-rank legacy log cursor is reversible only against a known rank set"
                )
        elif seen != set(expected.ranks):
            return CursorIncompatible(
                CURSOR_RESET_REQUIRED, "legacy log cursor rank set does not match this attempt's ranks"
            )
    return CursorResume(tuple(positions), attempt, 1)


def _bind(resume: CursorResume, expected: CursorContext | None) -> CursorOutcome:
    if expected is None:
        return resume
    for actual, exp, code, msg in (
        (resume.kind, expected.kind, CURSOR_KIND_MISMATCH, f"log cursor was minted for kind {resume.kind!r}"),
        (resume.mode, expected.mode, CURSOR_MODE_MISMATCH, f"log cursor was minted for the {resume.mode!r} read mode"),
        (
            resume.workload,
            expected.workload,
            CURSOR_WORKLOAD_MISMATCH,
            f"log cursor was minted for workload {resume.workload!r}",
        ),
        (
            resume.topology,
            expected.topology,
            CURSOR_TOPOLOGY_CHANGED,
            "log cursor was minted for a different attempt topology",
        ),
    ):
        if actual and exp and actual != exp:
            return CursorIncompatible(code, msg)
    if resume.attempt is not None and expected.attempt is not None and resume.attempt != expected.attempt:
        return CursorIncompatible(CURSOR_ATTEMPT_CHANGED, f"log cursor belongs to attempt {resume.attempt}")
    if expected.ranks is None:
        return resume
    allowed, present = set(expected.ranks), {p.rank for p in resume.positions}
    if not (present <= allowed):
        unknown = ", ".join(str(r) for r in sorted(present - allowed))
        return CursorIncompatible(CURSOR_UNKNOWN_RANK, f"log cursor names rank(s) outside this attempt: {unknown}")
    return replace(resume, missing_ranks=() if len(present) == len(allowed) else tuple(sorted(allowed - present)))


def split_log_cursor(value: str) -> tuple[int | None, dict[int, str]]:
    outcome = _decode_log_cursor(value, expected=None, require_rank_witness=False)
    return (outcome.attempt, outcome.cursors) if isinstance(outcome, CursorResume) else (None, {})


def log_cursor_v2_emission_enabled(environ: tp.Mapping[str, str] | None = None) -> bool:
    return (os.environ if environ is None else environ).get(LOG_CURSOR_V2_EMISSION_ENV, "").strip().lower() in _TRUTHY


def _validated_positions(positions: tp.Mapping[int, str] | tp.Sequence[CursorPosition]) -> list[CursorPosition]:
    live: list[CursorPosition] = []
    seen: set[int] = set()
    total = 0
    items: tp.Iterable[tuple[int, str, CursorPosition | None]] = (
        ((r, c, None) for r, c in positions.items())
        if isinstance(positions, tp.Mapping)
        else ((p.rank, p.cursor, p) for p in positions)
    )
    for rank, cursor, existing in items:
        if not _is_rank(rank):
            raise ValueError("structured log cursor ranks must be non-negative integers")
        if not isinstance(cursor, str):
            raise ValueError("structured log backend cursors must be strings")
        if not cursor:
            continue
        if (size := _utf8_len(cursor)) is None:
            raise ValueError("structured log backend cursors must be valid UTF-8")
        if size > _LOG_CURSOR_MAX_VALUE_BYTES:
            raise ValueError("structured log backend cursor exceeds the size limit")
        if (total := total + size) > _LOG_CURSOR_MAX_BYTES:
            raise ValueError("structured log cursor exceeds the size limit")
        if rank in seen:
            raise ValueError("structured log cursor ranks must be unique")
        seen.add(rank)
        live.append(existing if existing is not None else CursorPosition(rank, cursor))
    if len(live) > _LOG_CURSOR_MAX_ENTRIES:
        raise ValueError("structured log cursor exceeds the entry limit")
    if len(live) > 1:
        live.sort(key=_RECORD_RANK)
    return live


def encode_log_cursor(
    positions: tp.Mapping[int, str] | tp.Sequence[CursorPosition],
    *,
    context: CursorContext | None = None,
    bound: bool | None = None,
) -> str:
    """Encode per-rank backend positions into a deterministic opaque v2 cursor."""
    if not (live := _validated_positions(positions)):
        return ""
    ctx = context or CursorContext()
    if not (log_cursor_v2_emission_enabled() if bound is None else bound):
        doc: dict[str, object] = {
            "version": _LOG_CURSOR_VERSION,
            "attempt": ctx.attempt or 0,
            "cursors": [[p.rank, p.cursor] for p in live],
        }
    else:
        if ctx.attempt is None:
            raise ValueError("a bound structured log cursor requires an attempt")
        if ctx.kind not in _KNOWN_CURSOR_KINDS:
            raise ValueError(f"unknown structured log cursor kind {ctx.kind!r}")
        if ctx.mode not in _KNOWN_CURSOR_MODES:
            raise ValueError(f"unknown structured log cursor mode {ctx.mode!r}")
        doc = {
            "v": _LOG_CURSOR_VERSION,
            "kind": ctx.kind,
            "attempt": ctx.attempt,
            "topology": ctx.topology,
            "mode": ctx.mode,
            "workload": ctx.workload,
            "positions": [
                {
                    "rank": p.rank,
                    "cursor": p.cursor,
                    **({"cell": p.cell} if p.cell else {}),
                    **({"local": p.local} if p.local is not None else {}),
                }
                for p in live
            ],
        }
    raw = json.dumps(doc, separators=(",", ":"), sort_keys=False).encode("utf-8")
    result = f"{_LOG_CURSOR_PREFIX}{base64.urlsafe_b64encode(raw).decode('ascii').rstrip('=')}"
    if len(result) > _LOG_CURSOR_MAX_BYTES:
        raise ValueError("structured log cursor exceeds the size limit")
    return result


def join_log_cursor(attempt: int, cursors: tp.Mapping[int, str]) -> str:
    if not _is_rank(attempt):
        raise ValueError("structured log cursor attempt must be a non-negative integer")
    return encode_log_cursor(cursors, context=CursorContext(attempt=attempt))


ARCHIVE_OFFSET_PREFIX, ARCHIVE_SOURCE_PREFIX = "eyvan-archive-offset:", "eyvan-archive-source:"
ARCHIVE_POSITION_UNKNOWN = "archive_position_unknown"
ARCHIVE_POSITION_AMBIGUOUS = "archive_position_ambiguous"
ARCHIVE_POSITION_BEYOND_ARCHIVE = "archive_position_beyond_archive"
ARCHIVE_POSITION_MALFORMED = "archive_position_malformed"


@dataclass(frozen=True, slots=True)
class ArchiveOffset:
    rank: int
    offset: int


@dataclass(frozen=True, slots=True)
class ArchiveGap:
    rank: int
    reason: str
    detail: str
    position: str = ""


ArchivePlacement = ArchiveOffset | ArchiveGap


def encode_archive_offset(offset: int) -> str:
    if not _is_rank(offset):
        raise ValueError("an archive offset must be a non-negative integer")
    return f"{ARCHIVE_OFFSET_PREFIX}{offset}"


def encode_unplaced_archive_position(position: str) -> str:
    if not isinstance(position, str):
        raise ValueError("an archive source position must be a string")
    return position if position.startswith(ARCHIVE_SOURCE_PREFIX) else f"{ARCHIVE_SOURCE_PREFIX}{position}"


def is_archive_position(value: object) -> bool:
    return isinstance(value, str) and value.startswith((ARCHIVE_OFFSET_PREFIX, ARCHIVE_SOURCE_PREFIX))


def resolve_archive_position(position: str, line_cursors: tp.Sequence[str], *, rank: int) -> ArchivePlacement:
    """Place one presented position inside one rank's archived object."""
    if not position:
        return ArchiveOffset(rank, 0)
    if position.startswith(ARCHIVE_OFFSET_PREFIX):
        text = position[len(ARCHIVE_OFFSET_PREFIX) :]
        if not _CANONICAL_DECIMAL.match(text):
            return ArchiveGap(
                rank,
                ARCHIVE_POSITION_MALFORMED,
                f"archive offset {text!r} for rank {rank} is not a decimal integer",
                position,
            )
        try:
            offset = int(text)
        except ValueError:
            return ArchiveGap(
                rank,
                ARCHIVE_POSITION_MALFORMED,
                f"archive offset for rank {rank} exceeds the decimal conversion limit",
                position,
            )
        if offset > len(line_cursors):
            return ArchiveGap(
                rank,
                ARCHIVE_POSITION_BEYOND_ARCHIVE,
                (
                    f"rank {rank}'s archive holds {len(line_cursors)} line(s), "
                    f"fewer than the {offset} this position claims were already served"
                ),
                position,
            )
        return ArchiveOffset(rank, offset)
    source = position.removeprefix(ARCHIVE_SOURCE_PREFIX)
    matches = [idx for idx, cursor in enumerate(line_cursors) if cursor and cursor == source]
    if not matches:
        return ArchiveGap(
            rank,
            ARCHIVE_POSITION_UNKNOWN,
            f"no archived line for rank {rank} carries the presented source position",
            source,
        )
    if len(matches) > 1:
        return ArchiveGap(
            rank,
            ARCHIVE_POSITION_AMBIGUOUS,
            f"rank {rank}'s archive carries the presented source position {len(matches)} times",
            source,
        )
    return ArchiveOffset(rank, matches[0] + 1)


def log_page_from_json(payload: object) -> LogPage:
    """Rebuild a ``LogPage`` from its wire JSON object without coercing invalid fields."""
    if not isinstance(payload, dict):
        return LogPage(unavailable=True, detail="native worker returned a non-object log page")
    if not isinstance(raw_records := payload.get("records"), list):
        return LogPage(unavailable=True, detail="native worker returned a log page without a records list")
    records: list[LogRecord] = []
    append, record_cls, fromisoformat, utc, wire_get = (
        records.append,
        LogRecord,
        datetime.fromisoformat,
        UTC,
        _WIRE_STREAM.get,
    )
    for item in raw_records:
        if not isinstance(item, dict) or not isinstance(message := item.get("message"), str):
            return LogPage(unavailable=True, detail="native worker returned a malformed log record")
        stamp, parsed = item.get("timestamp"), None
        if stamp and isinstance(stamp, str):
            try:
                cand = fromisoformat(stamp)
                if cand.tzinfo is utc or (cand.tzinfo is not None and cand.utcoffset() is not None):
                    parsed = cand
            except ValueError:
                pass
        raw_stream = item.get("stream")
        if (stream := wire_get(raw_stream)) is None:
            stream = stream_for_priority(raw_stream if isinstance(raw_stream, (str, int)) else None)
        rank, pid = item.get("rank", 0), item.get("pid")
        raw_cursor, raw_host = item.get("cursor", ""), item.get("host")
        append(
            record_cls(
                message,
                stream,
                parsed,
                raw_cursor if type(raw_cursor) is str else str(raw_cursor),
                rank if (type(rank) is int and rank >= 0) or _is_rank(rank) else INVALID_LOG_RANK,
                pid if type(pid) is int or (isinstance(pid, int) and not isinstance(pid, bool)) else None,
                raw_host if isinstance(raw_host, str) else None,
            )
        )
    truncated = payload.get("truncated_ranks")
    truncated_ranks = (
        ()
        if truncated is None
        else tuple(r if _is_rank(r) else INVALID_LOG_RANK for r in truncated)
        if isinstance(truncated, list)
        else (INVALID_LOG_RANK,)
    )
    return LogPage(
        tuple(records),
        str(payload.get("next_cursor", "")),
        bool(payload.get("unavailable")),
        str(payload.get("detail", "")),
        truncated_ranks,
    )


def stream_for_priority(priority: str | int | None) -> LogStream:
    if priority is None:
        return "unknown"
    if not isinstance(priority, bool) and (direct := _PRIORITY_STREAM.get(priority)) is not None:
        return direct
    return _PRIORITY_STREAM.get(str(priority).strip(), "unknown")


_SYSTEMD_IDENTIFIER = "systemd"
_ROUTINE_UNIT_LINES = (
    "Started ",
    "Starting ",
    "Stopped ",
    "Stopping ",
    "Finished ",
    "Deactivated successfully",
    "Consumed ",
)
_ROUTINE_PROCESS_LINES = frozenset(
    (
        "PyTorch was not found. Models won't be available and only tokenizers, "
        "configuration and file/data utilities can be used.",
        "please install `torch` (cpu) if you want to use `AutoEasyDeLModel*.from_torch_pretrained`",
    )
)
_UNIT_CHATTER = re.compile(r"\.service: (?:" + "|".join(re.escape(line.strip()) for line in _ROUTINE_UNIT_LINES) + ")")
_WORKER_LAUNCH_CHATTER = re.compile(r"^(?:Starting |Started |Stopped ).*eyvan\.worker\.runtime\.callable_worker")
_GANG_JOINED_MARKER = "eyvan-gang-init-joined"
_UNIT_FILE_GONE_CHATTER = ".service: Failed to open /run/systemd/transient/"


def routine_unit_chatter(message: str) -> bool:
    return (
        bool(_UNIT_CHATTER.search(message))
        or bool(_WORKER_LAUNCH_CHATTER.match(message))
        or message.startswith(_GANG_JOINED_MARKER)
        or _UNIT_FILE_GONE_CHATTER in message
    )


_LOCAL_ADDRESS_LOCK = threading.Lock()
_LOCAL_ADDRESS_CACHE: str | None | bool = False


def _local_worker_address() -> str | None:
    global _LOCAL_ADDRESS_CACHE
    with _LOCAL_ADDRESS_LOCK:
        if _LOCAL_ADDRESS_CACHE is not False:
            return tp.cast("str | None", _LOCAL_ADDRESS_CACHE)
        address: str | None = None
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(("8.8.8.8", 80))
                address = probe.getsockname()[0]
        except OSError:
            address = None
        _LOCAL_ADDRESS_CACHE = address or None
        return tp.cast("str | None", _LOCAL_ADDRESS_CACHE)


_DEFAULT_SCAN_ONCE = json.decoder.JSONDecoder().scan_once


def parse_journal_json(payload: str, *, rank: int = 0) -> LogPage:
    """Parse ``journalctl --output=json`` lines into structured records."""
    records: list[LogRecord] = []
    append, record_cls, scan_once = records.append, LogRecord, _DEFAULT_SCAN_ONCE
    fromtimestamp, utc, priority_get = datetime.fromtimestamp, UTC, _PRIORITY_STREAM.get
    routine_process, systemd_id, local_host = _ROUTINE_PROCESS_LINES, _SYSTEMD_IDENTIFIER, _local_worker_address()
    cursor, last_pid_raw, last_pid, last_host_raw, last_host = "", None, None, None, None
    pos, total, find = 0, len(payload), payload.find
    while pos < total:
        nl = find("\n", pos)
        if nl == -1:
            nl = total
        start = pos
        while start < nl and payload[start] in " \t\r":
            start += 1
        pos = nl + 1
        if start >= nl or payload[start] != "{":
            continue
        try:
            entry, end = scan_once(payload, start)
        except (ValueError, StopIteration):
            continue
        if end != nl and payload[end:nl].strip():
            continue
        if type(entry) is not dict:
            continue
        get = entry.get
        message = get("MESSAGE")
        if type(message) is not str:
            if isinstance(message, list):
                message = bytes(x for x in message if isinstance(x, int)).decode("utf-8", errors="replace")
            elif not isinstance(message, str):
                continue
        if (raw_cursor := get("__CURSOR")) is not None:
            cursor = cursor_val = raw_cursor if type(raw_cursor) is str else str(raw_cursor)
        else:
            cursor_val = ""
        ident = get("SYSLOG_IDENTIFIER")
        if ident is None:
            ident = get("_COMM")
        if ident == systemd_id and (
            message.startswith(_ROUTINE_UNIT_LINES) or _UNIT_CHATTER.search(message) is not None
        ):
            continue
        if message in routine_process:
            continue
        raw_priority = get("PRIORITY")
        stream = priority_get(raw_priority) if raw_priority is not None and type(raw_priority) is not bool else None
        if stream is None:
            stream = stream_for_priority(raw_priority)
        ts: datetime | None = None
        if (raw_ts := get("__REALTIME_TIMESTAMP")) is not None:
            try:
                ts = fromtimestamp(int(raw_ts) * 1e-6, tz=utc)
            except (TypeError, ValueError):
                try:
                    ts = fromtimestamp(int(str(raw_ts)) * 1e-6, tz=utc)
                except (TypeError, ValueError):
                    ts = None
        if (raw_pid := get("_PID")) is None:
            pid = None
        elif raw_pid == last_pid_raw:
            pid = last_pid
        else:
            try:
                pid = int(raw_pid)
            except (TypeError, ValueError):
                pid = None
            last_pid_raw, last_pid = raw_pid, pid
        if local_host is not None:
            host = local_host
        elif (raw_host := get("_HOSTNAME")) == last_host_raw:
            host = last_host
        else:
            host = raw_host if type(raw_host) is str else None
            last_host_raw, last_host = raw_host, host
        append(record_cls(message, stream, ts, cursor_val, rank, pid, host))
    return LogPage(tuple(records), cursor)


_EPOCH = datetime.fromtimestamp(0, tz=UTC)
_RECORD_RANK, _RECORD_TS = attrgetter("rank"), attrgetter("timestamp")


def _record_sort_key(record: LogRecord) -> tuple[datetime, int]:
    return (record.timestamp or _EPOCH, record.rank)


def merge_pages(pages: tp.Mapping[int, LogPage]) -> LogPage:
    """Merge per-rank pages in timestamp/rank order while preserving unreachable ranks."""
    records: list[LogRecord] = []
    truncated: set[int] = set()
    details: list[str] = []
    for rank in sorted(pages):
        page = pages[rank]
        if page.truncated_ranks:
            truncated.update(page.truncated_ranks)
        if page.unavailable:
            if not page.truncated_ranks:
                truncated.add(rank)
            if page.detail:
                details.append(page.detail if page.truncated_ranks else f"rank {rank}: {page.detail}")
            continue
        if page.records:
            records.extend(page.records)
        if page.detail and page.truncated_ranks:
            details.append(page.detail)
    if len(records) > 1:
        try:
            records.sort(key=_RECORD_RANK)
            records.sort(key=_RECORD_TS)
        except TypeError:
            records.sort(key=_record_sort_key)
    return LogPage(tuple(records), "", bool(truncated) and not records, "; ".join(details), tuple(sorted(truncated)))


__all__ = (
    "ARCHIVE_OFFSET_PREFIX",
    "ARCHIVE_POSITION_AMBIGUOUS",
    "ARCHIVE_POSITION_BEYOND_ARCHIVE",
    "ARCHIVE_POSITION_MALFORMED",
    "ARCHIVE_POSITION_UNKNOWN",
    "ARCHIVE_SOURCE_PREFIX",
    "CURSOR_ATTEMPT_CHANGED",
    "CURSOR_DUPLICATE_KEY",
    "CURSOR_DUPLICATE_RANK",
    "CURSOR_INVALID_ATTEMPT",
    "CURSOR_INVALID_POSITION",
    "CURSOR_INVALID_RANK",
    "CURSOR_KIND_MISMATCH",
    "CURSOR_KIND_WORKLOAD_LOG",
    "CURSOR_LEAF_TOO_LARGE",
    "CURSOR_MALFORMED",
    "CURSOR_MISSING_FIELD",
    "CURSOR_MODE_ARCHIVE",
    "CURSOR_MODE_LIVE",
    "CURSOR_MODE_MISMATCH",
    "CURSOR_RESET_REQUIRED",
    "CURSOR_TOO_LARGE",
    "CURSOR_TOO_MANY_POSITIONS",
    "CURSOR_TOPOLOGY_CHANGED",
    "CURSOR_UNKNOWN_FIELD",
    "CURSOR_UNKNOWN_KIND",
    "CURSOR_UNKNOWN_MODE",
    "CURSOR_UNKNOWN_RANK",
    "CURSOR_UNSUPPORTED_VERSION",
    "CURSOR_WORKLOAD_MISMATCH",
    "INVALID_LOG_RANK",
    "LOG_CURSOR_V2_EMISSION_ENV",
    "ArchiveGap",
    "ArchiveOffset",
    "ArchivePlacement",
    "CursorContext",
    "CursorFresh",
    "CursorIncompatible",
    "CursorInvalid",
    "CursorOutcome",
    "CursorPosition",
    "CursorResume",
    "LogPage",
    "LogRecord",
    "LogStream",
    "decode_log_cursor",
    "encode_archive_offset",
    "encode_log_cursor",
    "encode_unplaced_archive_position",
    "is_archive_position",
    "join_log_cursor",
    "log_cursor_v2_emission_enabled",
    "log_page_from_json",
    "merge_pages",
    "parse_journal_json",
    "resolve_archive_position",
    "split_log_cursor",
    "stream_for_priority",
)
