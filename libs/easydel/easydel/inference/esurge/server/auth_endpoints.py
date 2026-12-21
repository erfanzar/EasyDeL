# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Admin endpoints for API key lifecycle management, statistics, and audit logging."""

from __future__ import annotations

import typing as tp
import uuid

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from easydel.workers.esurge.auth import PermissionDenied, QuotaExceeded, RateLimitExceeded
from easydel.workers.esurge.auth.auth_models import (
    ApiKeyPermissions,
    ApiKeyRole,
    ApiKeyStatus,
    QuotaConfig,
    RateLimitConfig,
)
from easydel.workers.esurge.auth.credentials import api_key_from_headers

_RATE_LIMIT_FIELDS = (
    "requests_per_minute",
    "requests_per_hour",
    "requests_per_day",
    "tokens_per_minute",
    "tokens_per_hour",
    "tokens_per_day",
)
_QUOTA_FIELDS = ("max_total_tokens", "max_total_requests", "monthly_token_limit", "monthly_request_limit")
_PERMISSION_FIELDS = (
    "allowed_models",
    "allowed_endpoints",
    "allowed_ip_addresses",
    "blocked_ip_addresses",
    "enable_streaming",
    "enable_function_calling",
    "max_tokens_per_request",
)
_BOOL_PERMISSION_FIELDS = ("enable_streaming", "enable_function_calling")


class _ApiKeyPolicyFields(BaseModel):
    """Shared optional rate-limit, quota, permission, and metadata fields for API keys."""

    description: str | None = Field(None, description="Optional description")
    expires_in_days: int | None = Field(None, description="Days until expiration (None = never expires)")
    requests_per_minute: int | None = Field(None, ge=0, description="Max requests per minute")
    requests_per_hour: int | None = Field(None, ge=0, description="Max requests per hour")
    requests_per_day: int | None = Field(None, ge=0, description="Max requests per day")
    tokens_per_minute: int | None = Field(None, ge=0, description="Max tokens per minute")
    tokens_per_hour: int | None = Field(None, ge=0, description="Max tokens per hour")
    tokens_per_day: int | None = Field(None, ge=0, description="Max tokens per day")
    max_total_tokens: int | None = Field(None, ge=0, description="Lifetime token limit")
    max_total_requests: int | None = Field(None, ge=0, description="Lifetime request limit")
    monthly_token_limit: int | None = Field(None, ge=0, description="Monthly token limit")
    monthly_request_limit: int | None = Field(None, ge=0, description="Monthly request limit")
    allowed_models: list[str] | None = Field(None, description="Allowed models (None = all)")
    allowed_endpoints: list[str] | None = Field(None, description="Allowed endpoints (None = all)")
    allowed_ip_addresses: list[str] | None = Field(None, description="Allowed IPs (None = all)")
    blocked_ip_addresses: list[str] | None = Field(None, description="Blocked IPs (None = none)")
    max_tokens_per_request: int | None = Field(None, ge=0, description="Max tokens per request")
    tags: list[str] | None = Field(None, description="Organization tags")
    metadata: dict[str, tp.Any] | None = Field(None, description="Custom metadata")


class CreateApiKeyRequest(_ApiKeyPolicyFields):
    """Request model for ``POST /v1/admin/keys``."""

    name: str = Field(..., description="Human-readable name for the key")
    role: ApiKeyRole = Field(ApiKeyRole.USER, description="Access control role")
    enable_streaming: bool = Field(True, description="Allow streaming requests")
    enable_function_calling: bool = Field(True, description="Allow function calling")


class UpdateApiKeyRequest(_ApiKeyPolicyFields):
    """Request model for ``PATCH /v1/admin/keys/{key_id}`` (unset fields remain unchanged)."""

    name: str | None = Field(None, description="Update key name")
    role: ApiKeyRole | None = Field(None, description="Update role")
    enable_streaming: bool | None = Field(None, description="Allow streaming requests")
    enable_function_calling: bool | None = Field(None, description="Allow function calling")

    @model_validator(mode="after")
    def _reject_null_boolean_permissions(self) -> UpdateApiKeyRequest:
        for field_name in _BOOL_PERMISSION_FIELDS:
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} must be a boolean, not null")
        return self


def _parse_enum_filter(value: str | None, enum_cls: type[ApiKeyRole] | type[ApiKeyStatus], label: str) -> tp.Any:
    if value is None:
        return None
    try:
        return enum_cls(value)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in enum_cls)
        raise HTTPException(
            status_code=400, detail=f"Invalid {label} filter: {value!r}. Allowed values: {allowed}"
        ) from exc


def _merge_subconfig(existing: tp.Any, cls: type, fields: tuple[str, ...], updates: dict[str, tp.Any]) -> tp.Any:
    if not any(f in updates for f in fields):
        return None
    return cls(**{f: (updates[f] if f in updates else getattr(existing, f)) for f in fields})


def _make_key_action_endpoint(
    manager_method: str,
    actor_kwarg: str,
    success_tpl: str,
    not_found_tpl: str = "API key not found: {key_id}",
) -> tp.Callable[..., tp.Awaitable[JSONResponse]]:
    """Build a parameterized admin key-lifecycle endpoint (revoke/suspend/reactivate/delete)."""

    async def _handler(self: AuthEndpointsMixin, key_id: str, raw_request: Request) -> JSONResponse:
        self._require_admin_role(raw_request)
        actor = self._admin_actor(raw_request)
        if not getattr(self.auth_manager, manager_method)(key_id, **{actor_kwarg: actor}):
            raise HTTPException(status_code=404, detail=not_found_tpl.format(key_id=key_id))
        return JSONResponse({"message": success_tpl.format(key_id=key_id), "key_id": key_id})

    _handler.__name__ = f"{manager_method}_endpoint"
    return _handler


class AuthEndpointsMixin:
    """Mixin adding admin API-key management endpoints to :class:`eSurgeApiServer`."""

    def _require_admin_role(self, raw_request: Request) -> None:
        """Verify that ``raw_request`` carries an authorized admin API key."""
        api_key = getattr(raw_request.state, "api_key", None) or api_key_from_headers(raw_request.headers)
        if not api_key:
            raise HTTPException(status_code=401, detail="API key required for this endpoint")
        if not hasattr(self, "auth_manager"):
            raise HTTPException(status_code=500, detail="Auth manager not initialized")

        metadata = self.auth_manager.validate_key(api_key)
        if not metadata:
            raise HTTPException(status_code=401, detail="Invalid or inactive API key")

        authorize = getattr(self.auth_manager, "authorize_request", None)
        reservation_id = None
        if authorize is not None:
            reservation_id = uuid.uuid4().hex
            try:
                metadata = authorize(
                    raw_key=api_key,
                    ip_address=raw_request.client.host if raw_request.client else None,
                    endpoint=raw_request.url.path,
                    reservation_id=reservation_id,
                )
            except (RateLimitExceeded, QuotaExceeded) as exc:
                raise HTTPException(status_code=429, detail=str(exc)) from exc
            except PermissionDenied as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc

        if metadata.role != ApiKeyRole.ADMIN:
            if reservation_id is not None:
                self.auth_manager.release_reservation(api_key, reservation_id=reservation_id)
            raise HTTPException(status_code=403, detail="Admin role required for this endpoint")

        raw_request.state.api_key = api_key
        raw_request.state.api_key_metadata = metadata
        if reservation_id is not None:
            raw_request.state.auth_reservation_id = reservation_id
            self.auth_manager.record_usage(api_key, 0, 0, reservation_id=reservation_id)
            raw_request.state.auth_reservation_completed = True

    def _admin_actor(self, raw_request: Request) -> str:
        admin_key = getattr(raw_request.state, "api_key", None)
        admin_meta = self.auth_manager.validate_key(admin_key)
        return admin_meta.name if admin_meta else "unknown"

    async def create_api_key_endpoint(self, request: CreateApiKeyRequest, raw_request: Request) -> JSONResponse:
        """``POST /v1/admin/keys`` - create a new API key and return its raw secret once."""
        self._require_admin_role(raw_request)
        try:
            rate_limits = RateLimitConfig(**{f: getattr(request, f) for f in _RATE_LIMIT_FIELDS})
            quota = QuotaConfig(**{f: getattr(request, f) for f in _QUOTA_FIELDS})
            permissions = ApiKeyPermissions(**{f: getattr(request, f) for f in _PERMISSION_FIELDS})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        raw_key, metadata = self.auth_manager.generate_api_key(
            name=request.name,
            role=request.role,
            description=request.description,
            created_by=self._admin_actor(raw_request),
            expires_in_days=request.expires_in_days,
            rate_limits=rate_limits,
            quota=quota,
            permissions=permissions,
            tags=request.tags,
            metadata=request.metadata,
        )
        return JSONResponse(
            {
                "key": raw_key,
                "key_id": metadata.key_id,
                "key_prefix": metadata.key_prefix,
                "name": metadata.name,
                "description": metadata.description,
                "role": metadata.role.value,
                "status": metadata.status.value,
                "created_at": metadata.created_at,
                "expires_at": metadata.expires_at,
                "message": "API key created successfully. Store this key securely - it won't be shown again!",
            },
            status_code=201,
        )

    async def list_api_keys_endpoint(
        self, raw_request: Request, role: str | None = None, status: str | None = None
    ) -> JSONResponse:
        """``GET /v1/admin/keys`` - list API key metadata with optional role/status filters."""
        self._require_admin_role(raw_request)
        keys = self.auth_manager.list_keys(
            role=_parse_enum_filter(role, ApiKeyRole, "role"),
            status=_parse_enum_filter(status, ApiKeyStatus, "status"),
        )
        return JSONResponse({"keys": [k.as_dict(include_sensitive=False) for k in keys], "total": len(keys)})

    async def get_api_key_endpoint(self, key_id: str, raw_request: Request) -> JSONResponse:
        """``GET /v1/admin/keys/{key_id}`` - return metadata for one API key."""
        self._require_admin_role(raw_request)
        metadata = self.auth_manager.get_key_by_id(key_id)
        if not metadata:
            raise HTTPException(status_code=404, detail=f"API key not found: {key_id}")
        return JSONResponse(metadata.as_dict(include_sensitive=False))

    async def update_api_key_endpoint(
        self, key_id: str, request: UpdateApiKeyRequest, raw_request: Request
    ) -> JSONResponse:
        """``PATCH /v1/admin/keys/{key_id}`` - partially update key fields, limits, quotas, or permissions."""
        self._require_admin_role(raw_request)
        existing = self.auth_manager.get_key_by_id(key_id)
        if not existing:
            raise HTTPException(status_code=404, detail=f"API key not found: {key_id}")

        updates = request.model_dump(exclude_unset=True)
        try:
            for bool_field in _BOOL_PERMISSION_FIELDS:
                if bool_field in updates and updates[bool_field] is None:
                    raise ValueError(f"{bool_field} must be a boolean, not null")
            rate_limits = _merge_subconfig(existing.rate_limits, RateLimitConfig, _RATE_LIMIT_FIELDS, updates)
            quota = _merge_subconfig(existing.quota, QuotaConfig, _QUOTA_FIELDS, updates)
            permissions = _merge_subconfig(existing.permissions, ApiKeyPermissions, _PERMISSION_FIELDS, updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        success = self.auth_manager.update_key(
            key_id=key_id,
            name=request.name,
            description=request.description,
            role=request.role,
            expires_in_days=request.expires_in_days,
            clear_expiry=("expires_in_days" in updates and request.expires_in_days is None),
            rate_limits=rate_limits,
            quota=quota,
            permissions=permissions,
            tags=request.tags,
            metadata=request.metadata,
            updated_by=self._admin_actor(raw_request),
        )
        if not success:
            raise HTTPException(status_code=404, detail=f"API key not found: {key_id}")
        updated = self.auth_manager.get_key_by_id(key_id)
        return JSONResponse({**updated.as_dict(include_sensitive=False), "message": "API key updated successfully"})

    revoke_api_key_endpoint = _make_key_action_endpoint(
        "revoke_key", "revoked_by", "API key {key_id} revoked successfully"
    )
    suspend_api_key_endpoint = _make_key_action_endpoint(
        "suspend_key", "suspended_by", "API key {key_id} suspended successfully"
    )
    reactivate_api_key_endpoint = _make_key_action_endpoint(
        "reactivate_key",
        "reactivated_by",
        "API key {key_id} reactivated successfully",
        not_found_tpl="API key not found or cannot be reactivated: {key_id}",
    )
    delete_api_key_endpoint = _make_key_action_endpoint(
        "delete_key", "deleted_by", "API key {key_id} deleted permanently"
    )

    async def rotate_api_key_endpoint(self, key_id: str, raw_request: Request) -> JSONResponse:
        """``POST /v1/admin/keys/{key_id}/rotate`` - issue a fresh secret for an existing key."""
        self._require_admin_role(raw_request)
        result = self.auth_manager.rotate_key(key_id, rotated_by=self._admin_actor(raw_request))
        if not result:
            raise HTTPException(status_code=404, detail=f"API key not found: {key_id}")
        new_raw_key, metadata = result
        return JSONResponse(
            {
                "key": new_raw_key,
                "key_id": metadata.key_id,
                "key_prefix": metadata.key_prefix,
                "name": metadata.name,
                "last_rotated_at": metadata.last_rotated_at,
                "message": "API key rotated successfully. Store the new key securely - it won't be shown again!",
            }
        )

    async def get_api_key_stats_endpoint(self, raw_request: Request) -> JSONResponse:
        """``GET /v1/admin/keys/stats`` - return aggregate API key statistics."""
        self._require_admin_role(raw_request)
        return JSONResponse(self.auth_manager.get_statistics())

    async def get_audit_logs_endpoint(
        self, raw_request: Request, limit: int = 100, key_id: str | None = None, action: str | None = None
    ) -> JSONResponse:
        """``GET /v1/admin/audit-logs`` - return chronological audit log entries."""
        self._require_admin_role(raw_request)
        logs = self.auth_manager.get_audit_logs(limit=limit, key_id=key_id, action=action)
        return JSONResponse({"logs": [log.as_dict() for log in logs], "total": len(logs)})
