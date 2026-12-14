# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared FastAPI request/response primitives for the Eyvan HTTP transport."""

from __future__ import annotations

import json
import math
import re
import typing as tp
from urllib.parse import urlsplit

from fastapi import Header, Path, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

ScopeQuery = tp.Annotated[str, Query(min_length=1, max_length=128, pattern=r"\S")]
OptScopeQuery = tp.Annotated[str | None, Query(min_length=1, max_length=128)]
SafePathId = tp.Annotated[str, Path(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]
IdempotencyHeader = tp.Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=200)]
OptIdempotencyHeader = tp.Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=200)]

_PUBLIC_URL_RE = re.compile(
    r"(https?)://(\[[0-9a-f:.]+\]|[\w.-]+)(?::([0-9]{1,5}))?(?:/[^\s?#\\\x00-\x1f\x7f]*)?",
    re.ASCII | re.IGNORECASE,
)
_DEFAULT_PORTS: tp.Final[dict[str, int]] = {"http": 80, "https": 443}


class StrictModel(BaseModel):
    """Pydantic request/response base rejecting unknown fields."""

    model_config = ConfigDict(extra="forbid")


class ApiModel(BaseModel):
    """Pydantic API base rejecting unknown fields and non-finite floats."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ScopedApiModel(ApiModel):
    """API model carrying required ``org_id`` and ``project_id`` scope fields."""

    org_id: str = Field(min_length=1, max_length=128)
    project_id: str = Field(min_length=1, max_length=128)


def normalized_origin(public_url: str, *, strict: bool = False) -> str | None:
    """Return canonical ``scheme://host[:port]`` origin for ``public_url``, or ``None`` if invalid."""

    if strict and not _PUBLIC_URL_RE.fullmatch(public_url):
        return None
    try:
        parsed = urlsplit(public_url)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    host = parsed.hostname
    if scheme not in _DEFAULT_PORTS or not host:
        return None
    if port is not None and (port < 0 or port > 65535):
        return None
    host_literal = f"[{host}]" if ":" in host else host
    origin = f"{scheme}://{host_literal}"
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        origin += f":{port}"
    return origin


def extract_bearer_token(request: Request) -> str | None:
    """Extract a non-empty ``Authorization: Bearer <token>`` value, or ``None``."""

    auth = request.headers.get("authorization", "").strip()
    if len(auth) < 7 or auth[:7].lower() != "bearer ":
        return None
    return auth[7:].strip() or None


def finite_number(value: object) -> float | None:
    """Coerce an int/float (excluding bool) to a finite float, or return ``None``."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        val = float(value)
    except OverflowError:
        return None
    return val if math.isfinite(val) else None


_LIST_ADAPTERS: dict[type[tp.Any], TypeAdapter[tp.Any]] = {}


def list_adapter(model_cls: type[tp.Any]) -> TypeAdapter[tp.Any]:
    """Return a cached ``TypeAdapter(list[model_cls])`` for fast JSON serialization."""

    adapter = _LIST_ADAPTERS.get(model_cls)
    if adapter is None:
        adapter = TypeAdapter(tp.cast(tp.Any, list)[model_cls])
        if len(_LIST_ADAPTERS) < 64:
            _LIST_ADAPTERS[model_cls] = adapter
    return adapter


def fast_json_response(
    payload: tp.Any,
    *,
    status_code: int = 200,
    headers: tp.Mapping[str, str] | None = None,
    adapter: TypeAdapter[tp.Any] | None = None,
) -> Response:
    """Serialize trusted models or plain dicts directly to JSON bytes without FastAPI re-validation."""

    if adapter is not None:
        raw: bytes | str = adapter.dump_json(payload, by_alias=True)
    elif isinstance(payload, BaseModel):
        raw = payload.model_dump_json(by_alias=True)
    else:
        raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return Response(content=raw, status_code=status_code, media_type="application/json", headers=headers)


def model_fields(model: BaseModel) -> dict[str, tp.Any]:
    """Return a shallow dict of top-level field values without re-dumping nested models."""
    return {name: getattr(model, name) for name in type(model).model_fields}


def iso_or_none(value: tp.Any) -> str | None:
    return None if value is None else str(value.isoformat())


async def verify_workload_capability(
    repository: tp.Any, signer: tp.Any, workload_id: str, token: str, *, missing_msg: str, invalid_msg: str
) -> tp.Any:
    """Verify a workload capability token against the workload's current generation."""
    from eyvan.artifacts._capability_tokens import InvalidCapabilityToken
    from eyvan.server.service.errors import AuthorizationError, ConflictError, NotFoundError

    if signer is None:
        raise ConflictError(missing_msg)
    async with repository.transaction() as tx:
        wl = await tx.get_workload(workload_id)
    if wl is None:
        raise NotFoundError(f"workload {workload_id!r} was not found")
    try:
        signer.verify(token, workload_id=workload_id, generation=wl.generation)
    except InvalidCapabilityToken as exc:
        raise AuthorizationError(invalid_msg) from exc
    return wl


__all__ = (
    "ApiModel",
    "IdempotencyHeader",
    "OptIdempotencyHeader",
    "OptScopeQuery",
    "SafePathId",
    "ScopeQuery",
    "ScopedApiModel",
    "StrictModel",
    "extract_bearer_token",
    "fast_json_response",
    "finite_number",
    "iso_or_none",
    "list_adapter",
    "model_fields",
    "normalized_origin",
    "verify_workload_capability",
)
