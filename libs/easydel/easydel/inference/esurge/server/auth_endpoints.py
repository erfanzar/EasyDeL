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

from easydel.workers.esurge.auth import InvalidApiKey, PermissionDenied, QuotaExceeded, RateLimitExceeded
from easydel.workers.esurge.auth.auth_models import (
    ApiKeyPermissions,
    ApiKeyRole,
    ApiKeyStatus,
    QuotaConfig,
    RateLimitConfig,
)
from easydel.workers.esurge.auth.credentials import api_key_from_headers

_BOOL_PERMISSION_FIELDS = ("enable_streaming", "enable_function_calling")
_BASE_KEY_FIELDS = ("name", "role", "description", "expires_in_days", "tags", "metadata")
_SUBCONFIG_SPECS: tuple[tuple[str, type, tuple[str, ...]], ...] = (
    (
        "rate_limits",
        RateLimitConfig,
        tuple(
            "requests_per_minute requests_per_hour requests_per_day tokens_per_minute tokens_per_hour tokens_per_day".split()
        ),
    ),
    (
        "quota",
        QuotaConfig,
        tuple("max_total_tokens max_total_requests monthly_token_limit monthly_request_limit".split()),
    ),
    (
        "permissions",
        ApiKeyPermissions,
        tuple(
            "allowed_models allowed_endpoints allowed_ip_addresses blocked_ip_addresses "
            "enable_streaming enable_function_calling max_tokens_per_request".split()
        ),
    ),
)
_NonNegInt = tp.Annotated[int | None, Field(None, ge=0)]


class _ApiKeyPolicyFields(BaseModel):
    """Shared optional rate-limit, quota, permission, and metadata fields for API keys."""

    description: str | None = None
    expires_in_days: int | None = None
    requests_per_minute: _NonNegInt = None
    requests_per_hour: _NonNegInt = None
    requests_per_day: _NonNegInt = None
    tokens_per_minute: _NonNegInt = None
    tokens_per_hour: _NonNegInt = None
    tokens_per_day: _NonNegInt = None
    max_total_tokens: _NonNegInt = None
    max_total_requests: _NonNegInt = None
    monthly_token_limit: _NonNegInt = None
    monthly_request_limit: _NonNegInt = None
    allowed_models: list[str] | None = None
    allowed_endpoints: list[str] | None = None
    allowed_ip_addresses: list[str] | None = None
    blocked_ip_addresses: list[str] | None = None
    max_tokens_per_request: _NonNegInt = None
    tags: list[str] | None = None
    metadata: dict[str, tp.Any] | None = None


class CreateApiKeyRequest(_ApiKeyPolicyFields):
    """Request model for ``POST /v1/admin/keys``."""

    name: str
    role: ApiKeyRole = ApiKeyRole.USER
    enable_streaming: bool = True
    enable_function_calling: bool = True


class UpdateApiKeyRequest(_ApiKeyPolicyFields):
    """Request model for ``PATCH /v1/admin/keys/{key_id}`` (unset fields remain unchanged)."""

    name: str | None = None
    role: ApiKeyRole | None = None
    enable_streaming: bool | None = None
    enable_function_calling: bool | None = None

    @model_validator(mode="after")
    def _reject_null_boolean_permissions(self) -> UpdateApiKeyRequest:
        for field_name in _BOOL_PERMISSION_FIELDS:
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} must be a boolean, not null")
        return self


def _authorize_api_key(
    auth_manager: tp.Any, raw_request: Request, raw_key: str, *, endpoint: str | None = None, **extra: tp.Any
) -> tuple[tp.Any, str]:
    """Authorize ``raw_key`` via ``auth_manager.authorize_request`` and map auth errors to HTTPException."""
    reservation_id = uuid.uuid4().hex
    ip_address = raw_request.client.host if raw_request.client else None
    try:
        meta = auth_manager.authorize_request(
            raw_key=raw_key, ip_address=ip_address, endpoint=endpoint, reservation_id=reservation_id, **extra
        )
        return meta, reservation_id
    except (RateLimitExceeded, QuotaExceeded) as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except InvalidApiKey as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except PermissionDenied as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


def _parse_enum_filter(value: str | None, enum_cls: type[ApiKeyRole] | type[ApiKeyStatus], label: str) -> tp.Any:
    if value is None:
        return None
    try:
        return enum_cls(value)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in enum_cls)
        raise HTTPException(400, f"Invalid {label} filter: {value!r}. Allowed values: {allowed}") from exc


def _build_policy_configs(
    source: tp.Any, *, existing: tp.Any | None = None, updates: dict[str, tp.Any] | None = None
) -> dict[str, tp.Any]:
    """Construct ``rate_limits``, ``quota``, and ``permissions`` configs for create or patch."""
    try:
        if updates is None:
            return {attr: cls(**{f: getattr(source, f) for f in fields}) for attr, cls, fields in _SUBCONFIG_SPECS}
        for bf in _BOOL_PERMISSION_FIELDS:
            if bf in updates and updates[bf] is None:
                raise ValueError(f"{bf} must be a boolean, not null")
        return {
            attr: (
                cls(**{f: updates[f] if f in updates else getattr(getattr(existing, attr), f) for f in fields})
                if any(f in updates for f in fields)
                else None
            )
            for attr, cls, fields in _SUBCONFIG_SPECS
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _make_key_action_endpoint(
    method: str, actor_kw: str, ok_tpl: str, err_tpl: str = "API key not found: {key_id}"
) -> tp.Callable[..., tp.Awaitable[JSONResponse]]:
    async def _handler(self: AuthEndpointsMixin, key_id: str, raw_request: Request) -> JSONResponse:
        self._require_admin_role(raw_request)
        if not getattr(self.auth_manager, method)(key_id, **{actor_kw: self._admin_actor(raw_request)}):
            raise HTTPException(status_code=404, detail=err_tpl.format(key_id=key_id))
        return JSONResponse({"message": ok_tpl.format(key_id=key_id), "key_id": key_id})

    _handler.__name__ = f"{method}_endpoint"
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
        if not (metadata := self.auth_manager.validate_key(api_key)):
            raise HTTPException(status_code=401, detail="Invalid or inactive API key")

        reservation_id = None
        if getattr(self.auth_manager, "authorize_request", None) is not None:
            metadata, reservation_id = _authorize_api_key(
                self.auth_manager, raw_request, api_key, endpoint=raw_request.url.path
            )
        if metadata.role != ApiKeyRole.ADMIN:
            if reservation_id is not None:
                self.auth_manager.release_reservation(api_key, reservation_id=reservation_id)
            raise HTTPException(status_code=403, detail="Admin role required for this endpoint")

        raw_request.state.api_key, raw_request.state.api_key_metadata = api_key, metadata
        if reservation_id is not None:
            raw_request.state.auth_reservation_id = reservation_id
            self.auth_manager.record_usage(api_key, 0, 0, reservation_id=reservation_id)
            raw_request.state.auth_reservation_completed = True

    def _admin_actor(self, raw_request: Request) -> str:
        meta = self.auth_manager.validate_key(getattr(raw_request.state, "api_key", None))
        return meta.name if meta else "unknown"

    def _require_key(self, key_id: str) -> tp.Any:
        if not (metadata := self.auth_manager.get_key_by_id(key_id)):
            raise HTTPException(status_code=404, detail=f"API key not found: {key_id}")
        return metadata

    async def create_api_key_endpoint(self, request: CreateApiKeyRequest, raw_request: Request) -> JSONResponse:
        """``POST /v1/admin/keys`` — create a new API key and return its raw secret once."""
        self._require_admin_role(raw_request)
        raw_key, meta = self.auth_manager.generate_api_key(
            **{k: getattr(request, k) for k in _BASE_KEY_FIELDS},
            created_by=self._admin_actor(raw_request),
            **_build_policy_configs(request),
        )
        body = {
            "key": raw_key,
            **{k: getattr(meta, k) for k in ("key_id", "key_prefix", "name", "description", "created_at", "expires_at")},
            "role": meta.role.value,
            "status": meta.status.value,
            "message": "API key created successfully. Store this key securely - it won't be shown again!",
        }
        return JSONResponse(body, status_code=201)

    async def list_api_keys_endpoint(
        self, raw_request: Request, role: str | None = None, status: str | None = None
    ) -> JSONResponse:
        """``GET /v1/admin/keys`` — list API key metadata with optional role/status filters."""
        self._require_admin_role(raw_request)
        keys = self.auth_manager.list_keys(
            role=_parse_enum_filter(role, ApiKeyRole, "role"), status=_parse_enum_filter(status, ApiKeyStatus, "status")
        )
        return JSONResponse({"keys": [k.as_dict(include_sensitive=False) for k in keys], "total": len(keys)})

    async def get_api_key_endpoint(self, key_id: str, raw_request: Request) -> JSONResponse:
        """``GET /v1/admin/keys/{key_id}`` — return metadata for one API key."""
        self._require_admin_role(raw_request)
        return JSONResponse(self._require_key(key_id).as_dict(include_sensitive=False))

    async def update_api_key_endpoint(
        self, key_id: str, request: UpdateApiKeyRequest, raw_request: Request
    ) -> JSONResponse:
        """``PATCH /v1/admin/keys/{key_id}`` — partially update key fields, limits, quotas, or permissions."""
        self._require_admin_role(raw_request)
        existing, updates = self._require_key(key_id), request.model_dump(exclude_unset=True)
        ok = self.auth_manager.update_key(
            key_id=key_id,
            **{k: getattr(request, k) for k in _BASE_KEY_FIELDS},
            clear_expiry=("expires_in_days" in updates and request.expires_in_days is None),
            updated_by=self._admin_actor(raw_request),
            **_build_policy_configs(request, existing=existing, updates=updates),
        )
        if not ok:
            raise HTTPException(status_code=404, detail=f"API key not found: {key_id}")
        return JSONResponse(
            {**self._require_key(key_id).as_dict(include_sensitive=False), "message": "API key updated successfully"}
        )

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
        err_tpl="API key not found or cannot be reactivated: {key_id}",
    )
    delete_api_key_endpoint = _make_key_action_endpoint(
        "delete_key", "deleted_by", "API key {key_id} deleted permanently"
    )

    async def rotate_api_key_endpoint(self, key_id: str, raw_request: Request) -> JSONResponse:
        """``POST /v1/admin/keys/{key_id}/rotate`` — issue a fresh secret for an existing key."""
        self._require_admin_role(raw_request)
        if not (result := self.auth_manager.rotate_key(key_id, rotated_by=self._admin_actor(raw_request))):
            raise HTTPException(status_code=404, detail=f"API key not found: {key_id}")
        new_raw_key, meta = result
        return JSONResponse(
            {
                "key": new_raw_key,
                **{k: getattr(meta, k) for k in ("key_id", "key_prefix", "name", "last_rotated_at")},
                "message": "API key rotated successfully. Store the new key securely - it won't be shown again!",
            }
        )

    async def get_api_key_stats_endpoint(self, raw_request: Request) -> JSONResponse:
        """``GET /v1/admin/keys/stats`` — return aggregate API key statistics."""
        self._require_admin_role(raw_request)
        return JSONResponse(self.auth_manager.get_statistics())

    async def get_audit_logs_endpoint(
        self, raw_request: Request, limit: int = 100, key_id: str | None = None, action: str | None = None
    ) -> JSONResponse:
        """``GET /v1/admin/audit-logs`` — return chronological audit log entries."""
        self._require_admin_role(raw_request)
        logs = self.auth_manager.get_audit_logs(limit=limit, key_id=key_id, action=action)
        return JSONResponse({"logs": [log.as_dict() for log in logs], "total": len(logs)})
