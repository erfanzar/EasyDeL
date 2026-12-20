# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One sanitized JSON representation for MCP text and structured results."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from eyvan.secrets import redact_secret_material

MAX_RESULT_CHARS = 16_000
REDACTED = "<redacted>"
_page_redactions: ContextVar[tuple[str, ...]] = ContextVar("mcp_page_redactions", default=())
_TOKEN = re.compile(r"eyv_[A-Za-z0-9_-]{16,}|(?i:\bbearer)\s+[A-Za-z0-9._~+/-]+=*")
_CREDENTIAL = re.compile(r"(?:^|[_-])(?:authorization|cookie|password|token|secret|api[_-]?key|private[_-]?key)$", re.I)
_CHECKPOINT_FIELDS = frozenset(
    {"checkpoint_uri", "checkpoint_output_uri", "checkpoint_hook", "checkpoint_path", "last_checkpoint_path"}
)
_STORAGE_ADDRESS = re.compile(r"\b(?:[a-z][a-z0-9+.-]{0,31}://)[^\s\"'<>]+", re.I)
# Keep identities and receipts even when a large execution spec precedes them.
_RECEIPT_FIELDS = (
    "status type idempotency_key replayed submitted cancel_requested id workload_id workflow_id launch_id "
    "inference_workflow_id inference_version "
    "run_id experiment_id plan_id deployment_id request_id org_id project_id state attempt revision created_by "
    "receipt_id preview_id watch_id alert_id issued deadline_at reclaimed freed_tpu_units checkpoint_ready can_requeue "
    "created_at updated_at name accelerator_type error detail message"
).split()
_RECORDS = ("body", "workload", "workflow", "launch", "run", "plan", "deployment", "request")


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    # Signed links and userinfo can appear in arbitrary diagnostics, including
    # dictionary keys. Preserve plain resource references used by manifests.
    text = _STORAGE_ADDRESS.sub(_safe_location, text)
    for secret in sorted(set(secrets) - {""}, key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    return _TOKEN.sub(REDACTED, redact_secret_material(text))


def _safe_location(match: re.Match[str]) -> str:
    value = match.group()
    authority = value.partition("://")[2].partition("/")[0]
    return REDACTED if "@" in authority or "?" in value or "#" in value else value


def redact_locations(text: str) -> str:
    """Historical log lines can outlive every raw checkpoint address kept by the plane."""
    return _STORAGE_ADDRESS.sub(REDACTED, text)


def _sanitize(value: object, secrets: tuple[str, ...]) -> object:
    if isinstance(value, dict):
        result = {}
        for name, child in value.items():
            key = redact_secrets(str(name), secrets)
            # Keep JSON schema descriptions and null/unset fields intact.
            if isinstance(child, str) and child and (_CREDENTIAL.search(key) or key in _CHECKPOINT_FIELDS):
                result[key] = REDACTED
            elif isinstance(child, str) and key in {"scheduling_reason", "failure_reason", "message"}:
                result[key] = redact_secrets(redact_locations(child), secrets)
            else:
                result[key] = _sanitize(child, secrets)
        return result
    if isinstance(value, (tuple, list)):
        return [_sanitize(item, secrets) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int)):
        return value
    return redact_secrets(str(value), secrets)


def _encode(value: object) -> str:
    # Escape lone surrogate code points, which cannot be encoded by JSONResponse.
    raw = json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return raw.encode("utf-8", errors="replace").decode("utf-8")


def _receipt(value: dict[str, object], omitted: list[str], path: str = "") -> dict[str, object]:
    result: dict[str, object] = {}
    for key in _RECEIPT_FIELDS:
        if key not in value or isinstance(value[key], (dict, list)):
            continue
        field = value[key]
        if isinstance(field, str) and len(field) > 512:
            if key not in {"error", "detail", "message"}:
                continue  # An incomplete identifier would point at a different object.
            field = field[:256] + "…"
            omitted.append(path + key)
        result[key] = field
    for key in _RECORDS:
        item = value.get(key)
        if isinstance(item, dict) and path.count(".") < 3:
            result[key] = _receipt(item, omitted, f"{path}{key}.")
    for key in value:
        if len(omitted) >= 16:
            break
        if key not in result:
            omitted.append(path + key[:64])
    return result


def workload_lookup(workload_id: str) -> dict[str, object]:
    return {"tool": "get_workload", "arguments": {"workload_id": workload_id}}


def _compact(value: object) -> dict[str, object]:
    omitted: list[str] = []
    result = _receipt(value, omitted) if isinstance(value, dict) else {}
    result.update(truncated=True, omitted=omitted or ["result"], next_action="Narrow the request or use the REST API.")
    body = result.get("body", result)
    if isinstance(body, dict):
        workload = body.get("workload", body)
        if isinstance(workload, dict) and isinstance(wid := workload.get("id"), str):
            if "workload" in body or wid.startswith("wl_"):
                result["next_action"] = workload_lookup(wid)
    return result


def page_cursor(context: tuple[str, ...], position: str) -> str:
    # Detect accidental cursor mixups. Not authorization: every page is read as the
    # current principal, and the controller validates the underlying log cursor.
    raw = json.dumps([*context, position], separators=(",", ":")).encode()
    return f"{hashlib.sha256(raw).hexdigest()[:24]}.{position}"


def resume_position(context: tuple[str, ...], token: str | None) -> str:
    if token is None:
        return ""
    position = token.partition(".")[2]
    if not position or token != page_cursor(context, position):
        raise ValueError("Invalid cursor; use the same user, scope, object and filters.")
    return position


@contextmanager
def page_redactions(secrets: tuple[str, ...]) -> Iterator[None]:
    """Use the final encoder's substitutions for every page built by this task."""
    token = _page_redactions.set(secrets)
    try:
        yield
    finally:
        _page_redactions.reset(token)


def fits_result(value: object) -> bool:
    """Check a complete page before advancing the cursor, including JSON escaping."""
    return len(_encode(_sanitize(value, _page_redactions.get()))) <= MAX_RESULT_CHARS


def page_revision(identities: Iterable[object]) -> str:
    """Detect changes to visible membership and order without placing resource names in a cursor."""
    data = json.dumps(list(identities), sort_keys=True, default=str).encode()
    return hashlib.sha256(data).hexdigest()[:24]


def list_page(
    rows: list[object],
    context: tuple[str, ...],
    limit: int | None,
    cursor: str | None,
    *,
    field: str = "items",
    metadata: dict[str, object] | None = None,
) -> list[object] | dict[str, object]:
    """Preserve small legacy results; size each page with its complete envelope."""
    if limit is None and cursor is None:
        legacy = rows if metadata is None else {**metadata, field: rows}
        if fits_result(legacy):
            return legacy
    # A changed budget or status needn't invalidate the page, but insertion, reordering or loss
    # of access to an item must never let a positional cursor skip the next visible item.
    revision = page_revision(row.get("id", row) if isinstance(row, dict) else row for row in rows)
    context = (*context, revision)
    position = resume_position(context, cursor)
    if position and (not position.isdecimal() or not 0 < int(position) < len(rows)):
        raise ValueError("Invalid cursor; restart from the first page.")
    start = int(position or 0)
    end = min(start + (limit or 25), len(rows))
    while True:
        page = {
            **(metadata or {}),
            "total": len(rows),
            field: rows[start:end],
            "next_cursor": page_cursor(context, str(end)) if end < len(rows) else None,
        }
        if fits_result(page):
            return page
        if end - start <= 1:
            raise ValueError("One record exceeds the MCP result limit; use the REST API.")
        end = start + (end - start) // 2


def bounded_text(value: object, limit: int = MAX_RESULT_CHARS, *, secrets: Iterable[str] = ()) -> str:
    """Keep small results unchanged; never slice a serialized document or runnable spec."""
    if limit < 2:
        raise ValueError("a JSON object needs at least two characters")
    safe = _sanitize(value, tuple(secrets))
    if len(text := _encode(safe)) <= limit:
        return text
    receipt = _compact(safe)
    if len(text := _encode(receipt)) <= limit:
        return text
    # Pathological field sizes or a caller's smaller budget: prioritize reconciliation.
    minimal: dict[str, object] = {}
    for key in ("truncated", "status", "idempotency_key", "replayed", "id", "workload_id", "error", "next_action"):
        if key in receipt:
            item = receipt[key]
            if key == "error":
                item = "Error detail omitted; check status and reconcile the operation."
            if len(_encode({**minimal, key: item})) <= limit:
                minimal[key] = item
    return _encode(minimal)
