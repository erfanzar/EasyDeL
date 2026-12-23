# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared storage configuration API helpers and curated MCP storage tools."""

from __future__ import annotations

import asyncio
import typing as tp
from dataclasses import replace
from pathlib import Path

from eyvan.records import Permission, Principal
from eyvan.server.api.collab_routes import require_any_active_permission
from eyvan.server.api.mcp_routes import McpScope, McpToolError, _Obj, _opt_str
from eyvan.server.api.schemas import StorageConfigUpdateRequest, StorageStatusResponse
from eyvan.server.service.errors import InputError
from eyvan.storage import (
    StorageConfigError,
    StorageConfigStore,
    StorageError,
    check_gcs_uri_locality,
    default_gcp_token_provider,
    detect_gcp_context,
    extract_bucket_from_gcs_http_url,
    extract_bucket_from_gcs_uri,
    resolve_bucket_location,
    validate_bucket_name,
    validate_region,
    zone_to_region,
)
from eyvan.storage import configure_storage as persist_storage_config
from eyvan.storage import storage_status as read_storage_status
from eyvan.storage._api import _storage_status_snapshot
from eyvan.storage._config import StorageConfigTooLargeError

if tp.TYPE_CHECKING:
    from fastapi import FastAPI

    from eyvan.server.service import ControlPlaneService


def _storage_config_path(app: FastAPI | None) -> Path | str | None:
    return getattr(app.state, "storage_config_path", None) if app is not None else None


def _norm_region_or_zone(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("region must be non-empty")
    try:
        return validate_region(cleaned)
    except ValueError:
        return zone_to_region(cleaned)


async def apply_storage_config_update(app: FastAPI | None, update: StorageConfigUpdateRequest) -> dict[str, tp.Any]:
    """Validate, atomically persist, and return refreshed Eyvan storage status."""
    store = StorageConfigStore(_storage_config_path(app))
    clear_project = update.clear_project or ("project" in update.model_fields_set and update.project is None)
    clear_monitoring = update.clear_monitoring or ("monitoring" in update.model_fields_set and update.monitoring is None)

    def _run() -> dict[str, object]:
        with store.patch_lock():
            previous = store.load().monitoring
            monitoring = update.monitoring
            if monitoring is not None and previous is None and monitoring.bucket is None:
                raise ValueError("monitoring.bucket is required when no monitoring bucket is configured yet")
            updated = persist_storage_config(
                project=update.project,
                clear_project=clear_project,
                auto_create=update.auto_create,
                monitoring_bucket=monitoring.bucket if monitoring else None,
                monitoring_location=monitoring.location if monitoring else None,
                monitoring_prefix=monitoring.prefix if monitoring else None,
                clear_monitoring=clear_monitoring,
                regional=update.regional,
                remove_regions=update.remove_regions,
                replace_regional=update.replace_regional,
                config_path=store.path,
            )
            previous_uri = previous.uri if previous else None
            new_uri = updated.monitoring.uri if updated.monitoring else None
            ctrl = getattr(app.state, "controller", None) if app is not None else None
            settings = getattr(ctrl, "settings", None)
            if previous_uri != new_uri and settings is not None and settings.tracking_store_uri in (None, previous_uri):
                ctrl.settings = replace(settings, tracking_store_uri=new_uri)
        return _storage_status_snapshot(store, updated, refresh_context=True)

    try:
        payload = await asyncio.to_thread(_run)
    except StorageConfigTooLargeError as exc:
        raise InputError(str(exc)) from None
    except StorageConfigError:
        raise
    except ValueError as exc:
        raise InputError(str(exc)) from None

    return StorageStatusResponse.model_validate(payload).model_dump(mode="json")


async def get_storage_status(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    """Read non-secret Eyvan storage configuration and detected GCP context."""
    del svc, p
    refresh = args.get("refresh_context", False)
    if not isinstance(refresh, bool):
        raise McpToolError("refresh_context must be a boolean", status=400)
    try:
        payload = await asyncio.to_thread(
            read_storage_status,
            config_path=_storage_config_path(sc.app),
            refresh_context=refresh,
        )
    except StorageError as exc:
        raise McpToolError(str(exc), status=503, kind=type(exc).__name__) from None
    return StorageStatusResponse.model_validate(payload).model_dump(mode="json")


async def configure_storage(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    """Update Eyvan storage settings (default project, auto-create, monitoring, regional buckets)."""
    svc.authorizer.require(p, Permission.MANAGE_FLEET)
    update = StorageConfigUpdateRequest.model_validate(args)
    try:
        return await apply_storage_config_update(sc.app, update)
    except StorageError as exc:
        raise McpToolError(str(exc), status=503, kind=type(exc).__name__) from None


async def check_storage_region(svc: ControlPlaneService, p: Principal, sc: McpScope, args: _Obj) -> _Obj:
    """Check whether a gs:// URI or GCS URL is local to a GCP/TPU region."""
    require_any_active_permission(svc, p)
    uri = _opt_str(args, "uri", 2048, req=True) or ""
    region = _opt_str(args, "region", 128)
    strict = args.get("strict", False)
    if not isinstance(strict, bool):
        raise McpToolError("strict must be a boolean", status=400)
    raw_allowed = args.get("allowed_buckets")
    if raw_allowed is not None:
        if not isinstance(raw_allowed, list) or not all(isinstance(item, str) for item in raw_allowed):
            raise McpToolError("allowed_buckets must be a list of bucket name strings", status=400)
        if len(raw_allowed) > 64:
            raise McpToolError("allowed_buckets cannot exceed 64 entries", status=400)
    bucket = extract_bucket_from_gcs_uri(uri) or extract_bucket_from_gcs_http_url(uri)
    if bucket is None:
        raise McpToolError(f"expected a gs:// URI or GCS URL, got {uri!r}", status=400)

    config_path = _storage_config_path(sc.app)
    try:
        allowlist = tuple(dict.fromkeys(validate_bucket_name(item) for item in (raw_allowed or ()) if item.strip()))
        if region is not None:
            host_region = _norm_region_or_zone(region)
        else:
            ctx = await asyncio.to_thread(detect_gcp_context, config_path=config_path)
            if not ctx.region:
                raise McpToolError(
                    "No target region provided and no active GCP/TPU region detected; pass `region`.",
                    status=400,
                )
            host_region = _norm_region_or_zone(ctx.region)
    except ValueError as exc:
        raise McpToolError(str(exc), status=400) from None

    resolver = (getattr(sc.app.state, "storage_location_resolver", None) if sc.app is not None else None) or (
        lambda b: resolve_bucket_location(b, token_provider=default_gcp_token_provider())
    )
    res = await asyncio.to_thread(
        check_gcs_uri_locality,
        uri,
        host_region=host_region,
        operation="check",
        allowed_buckets=allowlist,
        allow_multiregion=not strict,
        location_resolver=resolver,
        on_unknown="allow",
    )
    return {
        **{
            k: getattr(res, k)
            for k in ("uri", "bucket", "host_region", "bucket_location", "location_type", "allowed", "reason")
        },
        "allowlisted": bucket in set(allowlist),
    }


__all__ = (
    "apply_storage_config_update",
    "check_storage_region",
    "configure_storage",
    "get_storage_status",
)
