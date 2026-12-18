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

"""Authentication models and schemas for the eSurge API server."""

from __future__ import annotations

import time
import typing as tp
from dataclasses import dataclass, field, fields
from enum import StrEnum

_OPTIONAL_META = ("description", "created_by", "expires_at", "last_used_at", "last_rotated_at")
_COUNTER_META = (
    "total_requests",
    "total_prompt_tokens",
    "total_completion_tokens",
    "monthly_requests",
    "monthly_tokens",
)


def _fields_dict(instance: tp.Any) -> dict[str, tp.Any]:
    return {f.name: getattr(instance, f.name) for f in fields(instance)}


class _DictSerializable:
    def as_dict(self) -> dict[str, tp.Any]:
        """Serialize all dataclass fields to a JSON-compatible dictionary."""
        return _fields_dict(self)


class _NonNegativeConfig(_DictSerializable):
    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value is not None and value < 0:
                raise ValueError(f"{name} must be nonnegative or None")


class ApiKeyRole(StrEnum):
    """Role-based access control levels for API keys."""

    ADMIN = "admin"
    USER = "user"
    READONLY = "readonly"
    SERVICE = "service"


class ApiKeyStatus(StrEnum):
    """API key lifecycle status."""

    ACTIVE = "active"
    SUSPENDED = "suspended"
    EXPIRED = "expired"
    REVOKED = "revoked"


@dataclass
class RateLimitConfig(_NonNegativeConfig):
    """Sliding-window request and token rate-limit configuration (``None`` = unlimited)."""

    requests_per_minute: int | None = None
    requests_per_hour: int | None = None
    requests_per_day: int | None = None
    tokens_per_minute: int | None = None
    tokens_per_hour: int | None = None
    tokens_per_day: int | None = None


@dataclass
class QuotaConfig(_NonNegativeConfig):
    """Cumulative lifetime and monthly usage quotas (``None`` = unlimited)."""

    max_total_tokens: int | None = None
    max_total_requests: int | None = None
    monthly_token_limit: int | None = None
    monthly_request_limit: int | None = None


@dataclass
class ApiKeyPermissions(_DictSerializable):
    """Granular model, endpoint, IP, streaming, tool, and token permissions for an API key."""

    allowed_models: list[str] | None = None
    allowed_endpoints: list[str] | None = None
    allowed_ip_addresses: list[str] | None = None
    blocked_ip_addresses: list[str] | None = None
    enable_streaming: bool = True
    enable_function_calling: bool = True
    max_tokens_per_request: int | None = None

    def __post_init__(self) -> None:
        for attr in ("enable_streaming", "enable_function_calling"):
            if not isinstance(getattr(self, attr), bool):
                raise ValueError(f"{attr} must be a boolean")
        if self.max_tokens_per_request is not None and self.max_tokens_per_request < 0:
            raise ValueError("max_tokens_per_request must be nonnegative or None")


@dataclass
class ApiKeyMetadata:
    """Complete metadata record for a managed API key."""

    key_id: str
    key_prefix: str
    hashed_key: str
    name: str
    description: str | None = None
    role: ApiKeyRole = ApiKeyRole.USER
    status: ApiKeyStatus = ApiKeyStatus.ACTIVE
    created_at: float = field(default_factory=time.time)
    created_by: str | None = None
    expires_at: float | None = None
    last_used_at: float | None = None
    last_rotated_at: float | None = None
    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    monthly_requests: int = 0
    monthly_tokens: int = 0
    last_reset_month: int = field(default_factory=lambda: time.localtime().tm_mon)
    rate_limits: RateLimitConfig = field(default_factory=RateLimitConfig)
    quota: QuotaConfig = field(default_factory=QuotaConfig)
    permissions: ApiKeyPermissions = field(default_factory=ApiKeyPermissions)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, tp.Any] = field(default_factory=dict)

    def is_expired(self) -> bool:
        return self.expires_at is not None and time.time() > self.expires_at

    def is_active(self) -> bool:
        return self.status == ApiKeyStatus.ACTIVE and not self.is_expired()

    def update_last_used(self) -> None:
        self.last_used_at = time.time()

    def reset_monthly_counters_if_needed(self) -> None:
        current_month = time.localtime().tm_mon
        if current_month != self.last_reset_month:
            self.monthly_requests = self.monthly_tokens = 0
            self.last_reset_month = current_month

    def to_storage_dict(self) -> dict[str, tp.Any]:
        """Serialize all persisted fields (including ``hashed_key`` and ``last_reset_month``)."""
        data = _fields_dict(self)
        data.update(
            role=self.role.value,
            status=self.status.value,
            rate_limits=self.rate_limits.as_dict(),
            quota=self.quota.as_dict(),
            permissions=self.permissions.as_dict(),
        )
        return data

    def as_dict(self, include_sensitive: bool = False) -> dict[str, tp.Any]:
        """Serialize public metadata plus derived ``is_expired`` and ``total_tokens`` fields."""
        data = self.to_storage_dict()
        data.pop("last_reset_month", None)
        if not include_sensitive:
            data.pop("hashed_key", None)
        data["is_expired"] = self.is_expired()
        data["total_tokens"] = self.total_prompt_tokens + self.total_completion_tokens
        return data

    @classmethod
    def from_dict(cls, data: dict[str, tp.Any], *, require_hashed_key: bool = False) -> ApiKeyMetadata:
        """Reconstruct an :class:`ApiKeyMetadata` from a storage or wire dictionary."""
        raw_reset = data.get("last_reset_month")
        return cls(
            key_id=data["key_id"],
            key_prefix=data["key_prefix"],
            hashed_key=data["hashed_key"] if require_hashed_key else data.get("hashed_key", ""),
            name=data["name"],
            role=ApiKeyRole(data["role"]),
            status=ApiKeyStatus(data["status"]),
            created_at=data["created_at"],
            last_reset_month=time.localtime().tm_mon if raw_reset is None else raw_reset,
            rate_limits=RateLimitConfig(**data.get("rate_limits", {})),
            quota=QuotaConfig(**data.get("quota", {})),
            permissions=ApiKeyPermissions(**data.get("permissions", {})),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
            **{k: data.get(k) for k in _OPTIONAL_META},
            **{k: data.get(k, 0) for k in _COUNTER_META},
        )


@dataclass
class AuditLogEntry(_DictSerializable):
    """Audit log entry recording an API key lifecycle or authorization event."""

    timestamp: float = field(default_factory=time.time)
    key_id: str | None = None
    action: str = ""
    actor: str | None = None
    ip_address: str | None = None
    details: dict[str, tp.Any] = field(default_factory=dict)
    success: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, tp.Any]) -> AuditLogEntry:
        """Reconstruct an :class:`AuditLogEntry` from a serialized dict."""
        return cls(
            timestamp=data["timestamp"],
            action=data["action"],
            **{k: data[k] for k in ("key_id", "actor", "ip_address", "details", "success") if k in data},
        )
