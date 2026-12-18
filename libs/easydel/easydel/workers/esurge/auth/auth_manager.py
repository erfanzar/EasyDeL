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

"""Enhanced API key manager with RBAC, rate limiting, quotas, audit logging, and persistence."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
import typing as tp
from collections import defaultdict, deque
from pathlib import Path

from easydel.workers.loggers import get_logger

from .auth_models import (
    ApiKeyMetadata,
    ApiKeyPermissions,
    ApiKeyRole,
    ApiKeyStatus,
    AuditLogEntry,
    QuotaConfig,
    RateLimitConfig,
)
from .auth_storage import AuthStorage

logger = get_logger("AuthManager")
_MIN_API_KEY_LENGTH = 16


class RateLimitExceeded(Exception):
    """Raised when an API key exceeds a sliding-window request or token rate limit."""


class QuotaExceeded(Exception):
    """Raised when an API key exceeds a cumulative lifetime or monthly usage quota."""


class PermissionDenied(Exception):
    """Raised when an authorization check rejects a request (IP, role, endpoint, model, feature, token cap)."""


class InvalidApiKey(PermissionDenied):
    """Raised when the presented key is missing, unknown, revoked, suspended, or expired (HTTP 401)."""


class EnhancedApiKeyManager:
    """Thread-safe in-process API key manager with RBAC, rate limits, quotas, audit logging, and persistence."""

    _READONLY_ALLOWED_ENDPOINTS: tp.ClassVar[frozenset[str]] = frozenset(
        {"/health", "/liveness", "/readiness", "/metrics", "/v1/models", "/v1/models/{model_id}", "/v1/tools"}
    )
    _REQUEST_WINDOWS: tp.ClassVar[tuple[tuple[str, str, int, str], ...]] = (
        ("requests_per_minute", "requests_minute", 60, "requests/minute"),
        ("requests_per_hour", "requests_hour", 3600, "requests/hour"),
        ("requests_per_day", "requests_day", 86400, "requests/day"),
    )
    _TOKEN_WINDOWS: tp.ClassVar[tuple[tuple[str, str, int, str], ...]] = (
        ("tokens_per_minute", "tokens_minute", 60, "tokens/minute"),
        ("tokens_per_hour", "tokens_hour", 3600, "tokens/hour"),
        ("tokens_per_day", "tokens_day", 86400, "tokens/day"),
    )

    def __init__(
        self,
        require_api_key: bool = False,
        admin_key: str | None = None,
        enable_audit_logging: bool = True,
        max_audit_entries: int = 10000,
        storage_dir: str | Path | None = None,
        enable_persistence: bool = True,
        auto_save: bool = True,
        save_interval: float = 60.0,
    ) -> None:
        """Initialize the key manager, optionally hydrating persisted state and bootstrapping ``admin_key``."""
        self.require_api_key, self.enable_audit_logging = require_api_key, enable_audit_logging
        self.max_audit_entries, self.enable_persistence = max_audit_entries, enable_persistence
        self._keys: dict[str, ApiKeyMetadata] = {}
        self._key_id_to_hash: dict[str, str] = {}
        self._lock = threading.RLock()
        self._rate_limit_windows: dict[str, dict[str, deque]] = defaultdict(lambda: defaultdict(deque))
        self._token_usage_windows: dict[str, dict[str, deque]] = defaultdict(lambda: defaultdict(deque))
        self._reservations: dict[str, dict[str, int]] = defaultdict(dict)
        self._retired_key_hashes: dict[str, str] = {}
        self._audit_log: deque[AuditLogEntry] = deque(maxlen=max_audit_entries)

        self.storage: AuthStorage | None = None
        if enable_persistence:
            self.storage = AuthStorage(storage_dir=storage_dir, auto_save=auto_save, save_interval=save_interval)
            self._load_from_storage()
        if admin_key is not None:
            self._create_initial_admin_key(admin_key)

    @staticmethod
    def _hash_key(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def _load_from_storage(self) -> None:
        if not self.storage:
            return
        try:
            for hashed_key, metadata in self.storage.load_keys().items():
                self._keys[hashed_key] = metadata
                self._key_id_to_hash[metadata.key_id] = hashed_key
            if self.enable_audit_logging:
                self._audit_log.extend(self.storage.load_audit_logs()[-self.max_audit_entries :])
        except Exception as exc:
            logger.error(f"Failed to load from storage: {exc}")

    def _write_storage_snapshot(self) -> None:
        if not self.storage:
            return
        self.storage.save_keys(self._keys)
        if self.enable_audit_logging:
            self.storage.save_audit_logs(list(self._audit_log))
        self.storage.save_usage_stats(self.get_statistics())

    def flush(self) -> None:
        """Persist current state under the lock; propagate storage errors to the caller."""
        with self._lock:
            self._write_storage_snapshot()

    def close(self) -> None:
        """Flush pending state before an orderly shutdown."""
        self.flush()

    def _mark_dirty_and_save(self, durable: bool = True) -> None:
        if not self.storage:
            return
        self.storage.mark_dirty()
        if durable:
            self.flush()
        elif self.storage.should_auto_save():
            try:
                self._write_storage_snapshot()
            except Exception as exc:
                logger.error(f"Failed to save to storage: {exc}")

    def _create_initial_admin_key(self, key: str) -> None:
        if len(key) < _MIN_API_KEY_LENGTH:
            raise ValueError(
                f"admin_key must be at least {_MIN_API_KEY_LENGTH} characters long (got {len(key)}); "
                "the admin key would otherwise never be created."
            )
        if self._hash_key(key) not in self._keys:
            self.create_api_key(raw_key=key, name="Initial Admin Key", role=ApiKeyRole.ADMIN, created_by="system")

    def _log_audit(
        self,
        action: str,
        key_id: str | None = None,
        actor: str | None = None,
        ip_address: str | None = None,
        details: dict[str, tp.Any] | None = None,
        success: bool = True,
    ) -> None:
        if self.enable_audit_logging:
            entry = AuditLogEntry(
                key_id=key_id, action=action, actor=actor, ip_address=ip_address, details=details or {}, success=success
            )
            self._audit_log.append(entry)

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
        """Mint a fresh ``sk-...`` key and return ``(raw_key, metadata)``."""
        params = {k: v for k, v in locals().items() if k != "self"}
        raw_key = f"sk-{secrets.token_urlsafe(48)}"
        return raw_key, self.create_api_key(raw_key=raw_key, **params)

    def create_api_key(
        self,
        raw_key: str,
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
    ) -> ApiKeyMetadata:
        """Register a caller-supplied API key (minimum 16 chars) and return its metadata."""
        if not raw_key or len(raw_key) < _MIN_API_KEY_LENGTH:
            raise ValueError(f"API key must be at least {_MIN_API_KEY_LENGTH} characters long")
        hashed_key = self._hash_key(raw_key)
        with self._lock:
            if hashed_key in self._keys:
                raise ValueError("API key already exists")
            key_id = f"key_{secrets.token_hex(16)}"
            expires_at = time.time() + (expires_in_days * 86400) if expires_in_days is not None else None
            key_meta = ApiKeyMetadata(
                key_id=key_id,
                key_prefix=raw_key[:12] + "..." if len(raw_key) > 12 else raw_key,
                hashed_key=hashed_key,
                name=name,
                description=description,
                role=role,
                created_by=created_by,
                expires_at=expires_at,
                rate_limits=rate_limits or RateLimitConfig(),
                quota=quota or QuotaConfig(),
                permissions=permissions or ApiKeyPermissions(),
                tags=tags or [],
                metadata=metadata or {},
            )
            self._keys[hashed_key] = key_meta
            self._key_id_to_hash[key_id] = hashed_key
            self._log_audit(
                "key_created",
                key_id=key_id,
                actor=created_by,
                details={"name": name, "role": role.value, "expires_at": expires_at},
            )
            self._mark_dirty_and_save()
            return key_meta

    def validate_key(self, raw_key: str | None) -> ApiKeyMetadata | None:
        """Resolve ``raw_key`` to active :class:`ApiKeyMetadata` via constant-time hash lookup, or ``None``."""
        if not raw_key:
            return None
        hashed_key = self._hash_key(raw_key)
        metadata = self._keys.get(hashed_key)
        if metadata is None or not hmac.compare_digest(metadata.hashed_key, hashed_key):
            return None
        return metadata if metadata.is_active() else None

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
        """Run validity, permission, rate-limit, and quota checks and reserve budgets atomically."""
        with self._lock:
            metadata = self.validate_key(raw_key)
            if metadata is None:
                self._log_audit(
                    "request_denied", ip_address=ip_address, details={"reason": "invalid_key"}, success=False
                )
                raise InvalidApiKey("Invalid or inactive API key")

            metadata.update_last_used()
            kid, perms = metadata.key_id, metadata.permissions

            def deny(msg: str, reason: str, extra: dict[str, tp.Any] | None = None) -> tp.NoReturn:
                details = {"reason": reason, **(extra or {})}
                self._log_audit("request_denied", key_id=kid, ip_address=ip_address, details=details, success=False)
                raise PermissionDenied(msg)

            if ip_address is not None and (
                (perms.blocked_ip_addresses and ip_address in perms.blocked_ip_addresses)
                or (perms.allowed_ip_addresses is not None and ip_address not in perms.allowed_ip_addresses)
            ):
                deny(f"Access denied from IP address: {ip_address}", "ip_blocked")
            if metadata.role == ApiKeyRole.READONLY and (
                requested_tokens > 0
                or stream
                or uses_tools
                or not endpoint
                or not self._endpoint_allowed(self._READONLY_ALLOWED_ENDPOINTS, endpoint)
            ):
                deny(
                    f"Read-only API key is not permitted to access endpoint: {endpoint or 'unknown'}",
                    "readonly_role_restricted",
                    {"endpoint": endpoint},
                )
            if (
                endpoint is not None
                and perms.allowed_endpoints is not None
                and not self._endpoint_allowed(perms.allowed_endpoints, endpoint)
            ):
                deny(f"Access denied to endpoint: {endpoint}", "endpoint_blocked", {"endpoint": endpoint})
            if model and perms.allowed_models is not None and model not in perms.allowed_models:
                deny(f"Access denied to model: {model}", "model_blocked", {"model": model})
            if stream and not perms.enable_streaming:
                deny("Streaming responses are not permitted for this API key", "streaming_disabled")
            if uses_tools and not perms.enable_function_calling:
                deny("Function calling is not permitted for this API key", "function_calling_disabled")

            requested_tokens = max(requested_tokens, 0)
            if perms.max_tokens_per_request is not None and requested_tokens > perms.max_tokens_per_request:
                raise PermissionDenied(
                    f"Requested tokens ({requested_tokens}) exceeds limit ({perms.max_tokens_per_request})"
                )

            reservation_id = reservation_id if reservation_id is not None else secrets.token_hex(16)
            if reservation_id in self._reservations[kid]:
                raise ValueError("reservation_id is already in flight")

            self._check_rate_limits(metadata, requested_tokens)
            self._check_quotas(metadata, requested_tokens)
            now = time.time()
            for attr, win_key, _, _ in self._REQUEST_WINDOWS:
                if getattr(metadata.rate_limits, attr) is not None:
                    self._rate_limit_windows[kid][win_key].append(now)
            self._reservations[kid][reservation_id] = requested_tokens
            self._log_audit(
                "request_authorized", key_id=kid, ip_address=ip_address, details={"endpoint": endpoint, "model": model}
            )
            return metadata

    @staticmethod
    def _endpoint_matches(pattern: str, endpoint: str) -> bool:
        if pattern == endpoint:
            return True
        if "{" not in pattern:
            return False
        p_parts, e_parts = pattern.split("/"), endpoint.split("/")
        return len(p_parts) == len(e_parts) and all(
            bool(e) if (p.startswith("{") and p.endswith("}") and len(p) > 2) else p == e
            for p, e in zip(p_parts, e_parts, strict=True)
        )

    @classmethod
    def _endpoint_allowed(cls, patterns: tp.Iterable[str], endpoint: str) -> bool:
        return any(cls._endpoint_matches(p, endpoint) for p in patterns)

    def _check_rate_limits(self, metadata: ApiKeyMetadata, requested_tokens: int = 0) -> None:
        rl, now, kid = metadata.rate_limits, time.time(), metadata.key_id
        pending_tokens = sum(self._reservations[kid].values())
        for is_tokens, specs, store in (
            (False, self._REQUEST_WINDOWS, self._rate_limit_windows[kid]),
            (True, self._TOKEN_WINDOWS, self._token_usage_windows[kid]),
        ):
            for attr, win_key, duration, label in specs:
                if (limit := getattr(rl, attr)) is not None:
                    window = store[win_key]
                    self._clean_window(window, now, duration)
                    used = (
                        (sum(t for _, t in window) + pending_tokens + max(requested_tokens, 0))
                        if is_tokens
                        else len(window)
                    )
                    if (used > limit) if is_tokens else (used >= limit):
                        raise RateLimitExceeded(f"Rate limit exceeded: {limit} {label}")

    def _check_quotas(self, metadata: ApiKeyMetadata, requested_tokens: int) -> None:
        metadata.reset_monthly_counters_if_needed()
        quota, pending = metadata.quota, self._reservations[metadata.key_id]
        pending_tokens = sum(pending.values())
        total_tokens = metadata.total_prompt_tokens + metadata.total_completion_tokens
        for limit, used, strict, label in (
            (quota.max_total_tokens, total_tokens + pending_tokens + requested_tokens, False, "Total token"),
            (quota.max_total_requests, metadata.total_requests + len(pending), True, "Total request"),
            (
                quota.monthly_token_limit,
                metadata.monthly_tokens + pending_tokens + requested_tokens,
                False,
                "Monthly token",
            ),
            (quota.monthly_request_limit, metadata.monthly_requests + len(pending), True, "Monthly request"),
        ):
            if limit is not None and (used >= limit if strict else used > limit):
                raise QuotaExceeded(f"{label} quota exceeded: {limit}")

    @staticmethod
    def _clean_window(window: deque, current_time: float, window_size: int) -> None:
        cutoff = current_time - window_size
        while window and (window[0][0] if isinstance(window[0], (tuple, list)) else window[0]) < cutoff:
            window.popleft()

    def _metadata_for_accounting(self, raw_key: str) -> ApiKeyMetadata | None:
        hashed_key = self._hash_key(raw_key)
        metadata = self._keys.get(hashed_key)
        if (
            metadata is None
            and (key_id := self._retired_key_hashes.get(hashed_key)) is not None
            and self._reservations.get(key_id)
        ):
            return self.get_key_by_id(key_id)
        return metadata

    def _forget_retired_hashes(self, key_id: str) -> None:
        if not self._reservations.get(key_id):
            for h in [k for k, owner in self._retired_key_hashes.items() if owner == key_id]:
                del self._retired_key_hashes[h]

    def record_usage(
        self, raw_key: str | None, prompt_tokens: int, completion_tokens: int, reservation_id: str | None = None
    ) -> None:
        """Record actual token/request usage and reconcile the matching in-flight reservation."""
        if not raw_key:
            return
        prompt_tokens, completion_tokens = max(prompt_tokens, 0), max(completion_tokens, 0)
        total_tokens = prompt_tokens + completion_tokens
        with self._lock:
            metadata = self._metadata_for_accounting(raw_key)
            if metadata is None:
                return
            pending = self._reservations[metadata.key_id]
            if reservation_id is not None:
                if reservation_id not in pending:
                    return
                del pending[reservation_id]
            elif pending:
                del pending[next(iter(pending))]
            self._forget_retired_hashes(metadata.key_id)
            metadata.reset_monthly_counters_if_needed()
            metadata.total_requests += 1
            metadata.total_prompt_tokens += prompt_tokens
            metadata.total_completion_tokens += completion_tokens
            metadata.monthly_requests += 1
            metadata.monthly_tokens += total_tokens
            now, windows = time.time(), self._token_usage_windows[metadata.key_id]
            for attr, win_key, duration, _ in self._TOKEN_WINDOWS:
                if getattr(metadata.rate_limits, attr) is not None:
                    self._clean_window(windows[win_key], now, duration)
                    windows[win_key].append((now, total_tokens))
            self._mark_dirty_and_save(durable=False)

    def release_reservation(self, raw_key: str | None, reservation_id: str | None = None) -> bool:
        """Release an unconsumed quota/token reservation after request failure or cancellation."""
        if not raw_key:
            return False
        with self._lock:
            metadata = self._metadata_for_accounting(raw_key)
            if metadata is None:
                return False
            pending = self._reservations[metadata.key_id]
            target_id = next(iter(pending), None) if reservation_id is None else reservation_id
            if target_id not in pending:
                return False
            del pending[target_id]
            self._forget_retired_hashes(metadata.key_id)
            return True

    def _set_key_status(
        self, key_id: str, status: ApiKeyStatus, action: str, actor: str | None, disallow: tuple[ApiKeyStatus, ...] = ()
    ) -> bool:
        with self._lock:
            metadata = self.get_key_by_id(key_id)
            if metadata is None or metadata.status in disallow:
                return False
            metadata.status = status
            self._log_audit(action, key_id=key_id, actor=actor, details={"name": metadata.name})
            self._mark_dirty_and_save()
            return True

    def revoke_key(self, key_id: str, revoked_by: str | None = None) -> bool:
        """Permanently disable an API key."""
        return self._set_key_status(key_id, ApiKeyStatus.REVOKED, "key_revoked", revoked_by)

    def suspend_key(self, key_id: str, suspended_by: str | None = None) -> bool:
        """Temporarily suspend an API key (reversible with :meth:`reactivate_key`)."""
        return self._set_key_status(key_id, ApiKeyStatus.SUSPENDED, "key_suspended", suspended_by)

    def reactivate_key(self, key_id: str, reactivated_by: str | None = None) -> bool:
        """Move a suspended key back to ``ACTIVE`` (refuses revoked keys)."""
        return self._set_key_status(
            key_id, ApiKeyStatus.ACTIVE, "key_reactivated", reactivated_by, (ApiKeyStatus.REVOKED,)
        )

    def delete_key(self, key_id: str, deleted_by: str | None = None) -> bool:
        """Hard-delete a key and clear its rate-limit windows and pending reservations."""
        with self._lock:
            hashed_key = self._key_id_to_hash.get(key_id)
            metadata = self._keys.get(hashed_key) if hashed_key is not None else None
            if metadata is None or hashed_key is None:
                return False
            del self._keys[hashed_key], self._key_id_to_hash[key_id]
            self._reservations.pop(key_id, None)
            self._forget_retired_hashes(key_id)
            self._rate_limit_windows.pop(key_id, None)
            self._token_usage_windows.pop(key_id, None)
            self._log_audit("key_deleted", key_id=key_id, actor=deleted_by, details={"name": metadata.name})
            self._mark_dirty_and_save()
            return True

    def get_key_by_id(self, key_id: str) -> ApiKeyMetadata | None:
        """Return the in-memory :class:`ApiKeyMetadata` for ``key_id``, or ``None``."""
        hashed_key = self._key_id_to_hash.get(key_id)
        return self._keys.get(hashed_key) if hashed_key is not None else None

    def list_keys(
        self, role: ApiKeyRole | None = None, status: ApiKeyStatus | None = None, tags: list[str] | None = None
    ) -> list[ApiKeyMetadata]:
        """List managed keys, optionally filtered by role, status, and required tags."""
        with self._lock:
            keys = list(self._keys.values())
        return [
            k
            for k in keys
            if (not role or k.role == role)
            and (not status or k.status == status)
            and (not tags or all(t in k.tags for t in tags))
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
        """Apply a partial update to a managed key's metadata and audit the changes."""
        with self._lock:
            key_meta = self.get_key_by_id(key_id)
            if key_meta is None:
                return False
            changes: dict[str, tp.Any] = {}
            for attr, val, masked in (
                ("name", name, False),
                ("description", description, False),
                ("tags", tags, False),
                ("rate_limits", rate_limits, True),
                ("quota", quota, True),
                ("permissions", permissions, True),
            ):
                if val is not None:
                    setattr(key_meta, attr, val)
                    changes[attr] = "updated" if masked else val
            if role is not None:
                key_meta.role, changes["role"] = role, role.value
            if clear_expiry:
                key_meta.expires_at, changes["expires_at"] = None, None
            elif expires_in_days is not None:
                key_meta.expires_at = changes["expires_at"] = time.time() + (expires_in_days * 86400)
            if metadata is not None:
                key_meta.metadata.update(metadata)
                changes["metadata"] = "updated"
            self._log_audit("key_updated", key_id=key_id, actor=updated_by, details=changes)
            self._mark_dirty_and_save()
            return True

    def rotate_key(self, key_id: str, rotated_by: str | None = None) -> tuple[str, ApiKeyMetadata] | None:
        """Issue a fresh secret for ``key_id`` while preserving counters, quotas, and permissions."""
        with self._lock:
            old_metadata = self.get_key_by_id(key_id)
            if old_metadata is None:
                return None
            new_raw_key = f"sk-{secrets.token_urlsafe(48)}"
            new_hashed_key = self._hash_key(new_raw_key)
            if old_hashed_key := self._key_id_to_hash.get(key_id):
                if self._reservations.get(key_id):
                    self._retired_key_hashes[old_hashed_key] = key_id
                del self._keys[old_hashed_key]
            old_metadata.hashed_key = new_hashed_key
            old_metadata.key_prefix = new_raw_key[:12] + "..."
            old_metadata.last_rotated_at = time.time()
            self._keys[new_hashed_key] = old_metadata
            self._key_id_to_hash[key_id] = new_hashed_key
            self._log_audit("key_rotated", key_id=key_id, actor=rotated_by, details={"name": old_metadata.name})
            self._mark_dirty_and_save()
            return new_raw_key, old_metadata

    def get_audit_logs(
        self, limit: int = 100, key_id: str | None = None, action: str | None = None
    ) -> list[AuditLogEntry]:
        """Return newest-first audit log entries, optionally filtered by ``key_id`` and ``action``."""
        return [
            e
            for e in reversed(self._audit_log)
            if (not key_id or e.key_id == key_id) and (not action or e.action == action)
        ][:limit]

    def get_statistics(self) -> dict[str, tp.Any]:
        """Return aggregate key counts, cumulative request/token totals, and role breakdown."""
        with self._lock:
            vals = list(self._keys.values())
            by_role: dict[str, int] = defaultdict(int)
            for k in vals:
                by_role[k.role.value] += 1
            return {
                "total_keys": len(vals),
                "active_keys": sum(k.status == ApiKeyStatus.ACTIVE for k in vals),
                "suspended_keys": sum(k.status == ApiKeyStatus.SUSPENDED for k in vals),
                "revoked_keys": sum(k.status == ApiKeyStatus.REVOKED for k in vals),
                "expired_keys": sum(k.is_expired() for k in vals),
                "total_requests_all_keys": sum(k.total_requests for k in vals),
                "total_tokens_all_keys": sum(k.total_prompt_tokens + k.total_completion_tokens for k in vals),
                "keys_by_role": dict(by_role),
                "audit_log_entries": len(self._audit_log),
            }

    def get_persisted_statistics(self) -> dict[str, tp.Any]:
        """Return the last usage statistics snapshot written to disk, or ``{}``."""
        return self.storage.load_usage_stats() if self.storage else {}

    def clear_persisted_data(self) -> None:
        """Delete all persisted auth files (keys, audit logs, usage statistics)."""
        if self.storage:
            self.storage.clear_all()

    @property
    def enabled(self) -> bool:
        """Whether API key management is active."""
        return self.require_api_key or bool(self._keys)
