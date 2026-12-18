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

"""ZeroMQ REQ-socket client for the eSurge auth worker subprocess."""

from __future__ import annotations

import typing as tp

from easydel.workers._zmq_rpc import ZmqRpcClient

from .auth_manager import InvalidApiKey, PermissionDenied, QuotaExceeded, RateLimitExceeded
from .auth_models import (
    ApiKeyMetadata,
    ApiKeyPermissions,
    ApiKeyRole,
    ApiKeyStatus,
    AuditLogEntry,
    QuotaConfig,
    RateLimitConfig,
)

__all__ = ["AuthWorkerClient", "InvalidApiKey", "PermissionDenied", "QuotaExceeded", "RateLimitExceeded"]

_WORKER_EXCEPTIONS: dict[str, type[Exception]] = {
    cls.__name__: cls for cls in (InvalidApiKey, PermissionDenied, RateLimitExceeded, QuotaExceeded)
}


class AuthWorkerClient(ZmqRpcClient):
    """Thread-safe ZeroMQ REQ client for the eSurge auth worker."""

    def __init__(self, endpoint: str):
        """Connect a REQ socket to the auth worker at ``endpoint``."""
        super().__init__(endpoint, worker_name="Auth worker", error_map=_WORKER_EXCEPTIONS)

    def generate_api_key(
        self,
        name: str,
        role: ApiKeyRole = ApiKeyRole.USER,
        description: str | None = None,
        created_by: str | None = None,
        expires_in_days: int | None = None,
        rate_limits: RateLimitConfig | None = None,
        quota: QuotaConfig | None = None,
        permissions: ApiKeyPermissions | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, tp.Any] | None = None,
    ) -> tuple[str, ApiKeyMetadata]:
        """Mint a fresh ``sk-...`` API key via the worker."""
        params = {k: v for k, v in locals().items() if k != "self"}
        resp = self._call("generate_api_key", **params)
        return resp["raw_key"], self._deserialize_metadata(resp["metadata"])

    def validate_key(self, raw_key: str | None) -> ApiKeyMetadata | None:
        """Resolve a raw key to active metadata, or ``None`` if invalid."""
        meta = self._call("validate_key", raw_key=raw_key).get("metadata")
        return self._deserialize_metadata(meta) if meta else None

    def authorize_request(
        self,
        raw_key: str | None,
        ip_address: str | None = None,
        endpoint: str | None = None,
        model: str | None = None,
        requested_tokens: int = 0,
        stream: bool = False,
        uses_tools: bool = False,
        reservation_id: str | None = None,
    ) -> ApiKeyMetadata:
        """Run the worker's authorization pipeline, re-raising domain rejections locally."""
        params = {k: v for k, v in locals().items() if k != "self"}
        return self._deserialize_metadata(self._call("authorize_request", **params)["metadata"])

    def record_usage(
        self, raw_key: str | None, prompt_tokens: int, completion_tokens: int, reservation_id: str | None = None
    ) -> None:
        """Record token usage for a served request and reconcile its reservation."""
        params = {k: v for k, v in locals().items() if k != "self"}
        self._call("record_usage", **params)

    def release_reservation(self, raw_key: str | None, reservation_id: str | None = None) -> bool:
        """Release an admission after failure/cancellation without charging usage."""
        return self._call("release_reservation", raw_key=raw_key, reservation_id=reservation_id)["success"]

    def flush(self) -> None:
        """Persist pending authentication state without stopping the worker."""
        self._call("flush")

    def revoke_key(self, key_id: str, revoked_by: str | None = None) -> bool:
        """Permanently disable a key via the worker."""
        return self._call("revoke_key", key_id=key_id, revoked_by=revoked_by)["success"]

    def suspend_key(self, key_id: str, suspended_by: str | None = None) -> bool:
        """Temporarily suspend a key via the worker."""
        return self._call("suspend_key", key_id=key_id, suspended_by=suspended_by)["success"]

    def reactivate_key(self, key_id: str, reactivated_by: str | None = None) -> bool:
        """Move a suspended key back to active state via the worker."""
        return self._call("reactivate_key", key_id=key_id, reactivated_by=reactivated_by)["success"]

    def delete_key(self, key_id: str, deleted_by: str | None = None) -> bool:
        """Hard-delete a key from the worker store."""
        return self._call("delete_key", key_id=key_id, deleted_by=deleted_by)["success"]

    def get_key_by_id(self, key_id: str) -> ApiKeyMetadata | None:
        """Fetch a key's metadata record by ID, or ``None`` if absent."""
        meta = self._call("get_key_by_id", key_id=key_id).get("metadata")
        return self._deserialize_metadata(meta) if meta else None

    def list_keys(
        self, role: ApiKeyRole | None = None, status: ApiKeyStatus | None = None, tags: list[str] | None = None
    ) -> list[ApiKeyMetadata]:
        """List managed keys, optionally filtered by role, status, and tags."""
        return [
            self._deserialize_metadata(k) for k in self._call("list_keys", role=role, status=status, tags=tags)["keys"]
        ]

    def update_key(
        self,
        key_id: str,
        name: str | None = None,
        description: str | None = None,
        role: ApiKeyRole | None = None,
        expires_in_days: int | None = None,
        rate_limits: RateLimitConfig | None = None,
        quota: QuotaConfig | None = None,
        permissions: ApiKeyPermissions | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, tp.Any] | None = None,
        updated_by: str | None = None,
        clear_expiry: bool = False,
    ) -> bool:
        """Apply a partial update to a managed key via the worker."""
        params = {k: v for k, v in locals().items() if k != "self"}
        return self._call("update_key", **params)["success"]

    def rotate_key(self, key_id: str, rotated_by: str | None = None) -> tuple[str, ApiKeyMetadata] | None:
        """Issue a fresh secret for ``key_id`` while preserving metadata, or ``None`` if missing."""
        resp = self._call("rotate_key", key_id=key_id, rotated_by=rotated_by)
        if resp.get("raw_key") is None or resp.get("metadata") is None:
            return None
        return resp["raw_key"], self._deserialize_metadata(resp["metadata"])

    def get_audit_logs(
        self, limit: int = 100, key_id: str | None = None, action: str | None = None
    ) -> list[AuditLogEntry]:
        """Fetch newest-first audit-log entries from the worker."""
        return [
            AuditLogEntry(**e) for e in self._call("get_audit_logs", limit=limit, key_id=key_id, action=action)["logs"]
        ]

    def get_statistics(self) -> dict[str, tp.Any]:
        """Fetch aggregate auth statistics from the worker."""
        return self._call("get_statistics")["statistics"]

    def _deserialize_metadata(self, data: dict[str, tp.Any]) -> ApiKeyMetadata:
        return ApiKeyMetadata.from_dict(data)
