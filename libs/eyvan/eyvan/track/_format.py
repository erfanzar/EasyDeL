# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Immutable gzip-NDJSON storage format shared by the tracking client and tracker.

Standard library only (imported inside training jobs). Layout under a scope root::

    <scope-root>/<run_id>/<stream>/a<attempt>-r<rank>-<writer>-<seq>.ndjson.gz
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import typing as tp
import zlib
from dataclasses import dataclass

FORMAT_VERSION = 1
TRACKING_URI_ENV = "EYVAN_TRACKING_URI"
BLOB_DIR = "blobs"
MAX_HIST_BINS = 512
STREAM_META = "meta"
STREAM_SCALARS = "scalars"
STREAM_HIST = "hist"
STREAM_EPISODES = "episodes"
STREAM_ROLLOUTS = "rollouts"
STREAM_COMPLETIONS = "completions"
STREAM_TABLES = "tables"
STREAM_MEDIA = "media"
STREAMS: tuple[str, ...] = tuple("meta scalars hist episodes rollouts completions tables media".split())
MEDIA_TYPES: dict[str, str] = dict(
    p.split(":")
    for p in (
        "image/png:png image/jpeg:jpg image/gif:gif image/webp:webp "
        "video/mp4:mp4 video/webm:webm audio/wav:wav audio/mpeg:mp3 audio/ogg:ogg"
    ).split()
)
EPISODE_KINDS: tuple[str, ...] = ("train", "eval")
META_START = "start"
META_CONFIG = "config"
META_SUMMARY = "summary"
META_STATS = "stats"
META_FINISH = "finish"
META_OPS: tuple[str, ...] = (META_START, META_CONFIG, META_SUMMARY, META_STATS, META_FINISH)
FINISH_STATUSES: tuple[str, ...] = ("finished", "failed", "aborted")
SEGMENT_SUFFIX = ".ndjson.gz"
MAX_COMPRESSED_SEGMENT_BYTES = MAX_SEGMENT_BYTES = MAX_SEGMENT_LINE_BYTES = 256 * 1024 * 1024
MAX_SEGMENT_RECORDS = 1_000_000
MAX_ATTEMPT = 9999
MAX_RANK = 9999
MAX_SEQ = 99_999_999

_SHA256 = re.compile(r"[0-9a-f]{64}")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_STREAM = re.compile(r"[a-z][a-z0-9_]{0,31}")
_WRITER = re.compile(r"[0-9a-f]{12}")
_SEGMENT = re.compile(r"a(\d{4})-r(\d{4})-([0-9a-f]{12})-(\d{8})" + re.escape(SEGMENT_SUFFIX))
_RUN_ID_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_NONFINITE_ENCODED = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}
_COMPRESS_LEVEL = 4

try:
    import _json as _cjson  # type: ignore[import-not-found]
    from json.encoder import encode_basestring as _encode_str

    _C_ENCODER: tp.Any = _cjson.make_encoder(None, None, _encode_str, None, ":", ",", False, False, False)
except Exception:
    _C_ENCODER = None
_PY_ENCODE = json.JSONEncoder(separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode
_DECODER = json.JSONDecoder()
_JSON_DECODE = _DECODER.decode
_RAW_DECODE = _DECODER.raw_decode


def ensure(cond: bool, msg: str, err: type[Exception] = ValueError) -> None:
    """Raise ``err(msg)`` when ``cond`` is false."""
    if not cond:
        raise err(msg)


def validate_run_id(run_id: str) -> str:
    """Return ``run_id`` unchanged, or raise ``ValueError`` when it cannot be one path segment."""
    msg = f"invalid run id {run_id!r}: use 1-128 letters, digits, '.', '_' or '-', starting with a letter or digit"
    ensure(isinstance(run_id, str) and bool(_RUN_ID.fullmatch(run_id)) and run_id not in {".", ".."}, msg)
    return run_id


def validate_stream(stream: str) -> str:
    """Return ``stream`` unchanged, or raise when it is not a stream directory name."""
    ensure(isinstance(stream, str) and bool(_STREAM.fullmatch(stream)), f"invalid stream name {stream!r}")
    return stream


def run_id_for_workload(workload_id: str) -> str:
    """Derive the stable run id for an Eyvan workload so retries resume the same run."""
    cleaned = _RUN_ID_UNSAFE.sub("-", workload_id.strip()).strip("-._")
    ensure(bool(cleaned), f"workload id {workload_id!r} cannot form a run id")
    return validate_run_id(cleaned[:128])


@dataclass(frozen=True, slots=True)
class SegmentName:
    """Identity of one immutable segment within a run's stream directory."""

    attempt: int
    rank: int
    writer: str
    seq: int

    def __post_init__(self) -> None:
        for fn, v, c in (
            ("attempt", self.attempt, MAX_ATTEMPT),
            ("rank", self.rank, MAX_RANK),
            ("seq", self.seq, MAX_SEQ),
        ):
            ensure(not isinstance(v, bool) and isinstance(v, int) and 0 <= v <= c, f"segment {fn} must be 0..{c}")
        ensure(isinstance(self.writer, str) and bool(_WRITER.fullmatch(self.writer)), "writer must be 12 lowercase hex")

    @property
    def filename(self) -> str:
        return f"a{self.attempt:04d}-r{self.rank:04d}-{self.writer}-{self.seq:08d}{SEGMENT_SUFFIX}"

    @classmethod
    def parse(cls, filename: str) -> SegmentName | None:
        if (m := _SEGMENT.fullmatch(filename)) is None:
            return None
        att, rank, writer, seq = m.groups()
        return cls(attempt=int(att), rank=int(rank), writer=writer, seq=int(seq))


def segment_key(run_id: str, stream: str, name: SegmentName) -> str:
    return f"{validate_run_id(run_id)}/{validate_stream(stream)}/{name.filename}"


def validate_sha256(digest: str) -> str:
    ensure(isinstance(digest, str) and bool(_SHA256.fullmatch(digest)), "blob digest must be 64 lowercase hex")
    return digest


def blob_key(run_id: str, digest: str) -> str:
    return f"{validate_run_id(run_id)}/{BLOB_DIR}/{validate_sha256(digest)}"


def encode_value(value: float) -> float | str:
    """Spell one metric value for JSON: finite floats as numbers, non-finite as strings."""
    num = value if type(value) is float else float(value)
    return num if math.isfinite(num) else ("nan" if math.isnan(num) else ("inf" if num > 0 else "-inf"))


def decode_value(raw: object) -> float:
    """Inverse of :func:`encode_value`; raises ``ValueError`` for anything else."""
    rt = type(raw)
    if rt is float or rt is int:
        return float(tp.cast(float, raw))
    ensure(not isinstance(raw, bool), "a boolean is not a metric value")
    if isinstance(raw, int | float):
        return float(raw)
    if isinstance(raw, str) and raw in _NONFINITE_ENCODED:
        return _NONFINITE_ENCODED[raw]
    raise ValueError(f"unsupported encoded metric value {raw!r}")


def encode_json(obj: object) -> str:
    """Encode ``obj`` as compact strict JSON using the cached C encoder when available."""
    return _C_ENCODER(obj, 0)[0] if _C_ENCODER is not None else _PY_ENCODE(obj)


def encode_segment(records: tp.Iterable[tp.Mapping[str, object]]) -> bytes:
    """Serialize records as deterministic gzip NDJSON (``mtime=0``, compact JSON)."""
    enc = _C_ENCODER
    lines = [enc(r, 0)[0] for r in records] if enc is not None else [_PY_ENCODE(r) for r in records]
    payload = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""
    return gzip.compress(payload, compresslevel=_COMPRESS_LEVEL, mtime=0)


def decode_segment(data: bytes) -> list[dict[str, object]]:
    """Parse bounded gzip NDJSON; corrupt or oversized segments raise ``ValueError``."""
    ensure(len(data) <= MAX_COMPRESSED_SEGMENT_BYTES, "tracking segment exceeds the compressed byte limit")
    max_bytes = MAX_SEGMENT_BYTES
    max_line = MAX_SEGMENT_LINE_BYTES
    max_records = MAX_SEGMENT_RECORDS
    chunks = bytearray()
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as handle:
            while chunk := handle.read(min(1024 * 1024, max_bytes - len(chunks) + 1)):
                chunks.extend(chunk)
                ensure(len(chunks) <= max_bytes, "tracking segment exceeds the decompressed byte limit")
    except ValueError:
        raise
    except (OSError, EOFError, zlib.error):
        raise ValueError("corrupt tracking segment") from None
    if not chunks:
        return []
    if max_line < max_bytes:
        raw_lines = bytes(chunks).split(b"\n")
        last_raw = len(raw_lines) - 1
        ensure(all(len(rl) + (i < last_raw) <= max_line for i, rl in enumerate(raw_lines)), "line byte limit exceeded")
    try:
        text_all = chunks.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("corrupt tracking segment") from None
    # Split strictly on LF so Unicode separators (\u0085, \u2028, \u2029) stay inside JSON strings.
    records: list[dict[str, object]] = []
    decode = _JSON_DECODE
    raw_decode = _RAW_DECODE
    for idx, line in enumerate(text_all.split("\n"), 1):
        if not line or not line.strip():
            continue
        ensure(len(records) < max_records, "tracking segment exceeds the record count limit")
        try:
            if line[0] == "{" and line[-1] == "}":
                record, end = raw_decode(line, 0)
                if end != len(line):
                    record = decode(line)
            else:
                record = decode(line)
        except json.JSONDecodeError:
            raise ValueError(f"corrupt tracking segment line {idx}") from None
        ensure(type(record) is dict, f"tracking segment line {idx} is not a JSON object")
        records.append(record)
    return records
