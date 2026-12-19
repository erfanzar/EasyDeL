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

"""Persistent JSON storage for eSurge API keys, audit logs, and usage statistics."""

from __future__ import annotations

import json
import threading
import time
import typing as tp
from pathlib import Path

from easydel.workers._zmq_rpc import atomic_write_bytes, read_json_with_backup
from easydel.workers.loggers import get_logger

from .auth_models import ApiKeyMetadata, AuditLogEntry

logger = get_logger("AuthStorage")


class AuthStorage:
    """Thread-safe, atomic JSON storage for API keys, audit logs, and usage stats."""

    def __init__(
        self,
        storage_dir: str | Path | None = None,
        auto_save: bool = True,
        save_interval: float = 60.0,
    ) -> None:
        """Initialize auth storage under ``storage_dir`` (default ``~/.cache/esurge-auth``)."""
        self.storage_dir = Path.home() / ".cache" / "esurge-auth" if storage_dir is None else Path(storage_dir)
        self.auto_save, self.save_interval = auto_save, save_interval
        self.keys_file = self.storage_dir / "keys.json"
        self.audit_logs_file = self.storage_dir / "audit_logs.json"
        self.stats_file = self.storage_dir / "usage_stats.json"
        self._lock = threading.Lock()
        self._dirty = False
        self._last_save = time.time()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Auth storage initialized at: {self.storage_dir}")

    def _atomic_write(self, file_path: Path, data: str) -> None:
        atomic_write_bytes(file_path, data.encode("utf-8"), keep_backup=True, append_suffix=False, log=logger)

    def _save_payload_unlocked(self, path: Path, payload: dict[str, tp.Any], label: str) -> None:
        try:
            serialized = json.dumps({"version": "1.0", "saved_at": time.time(), **payload}, indent=2, ensure_ascii=False)
            self._atomic_write(path, serialized)
        except Exception as exc:
            logger.error(f"Failed to save {label}: {exc}")
            raise

    def _load_field(self, path: Path, field_name: str, default: tp.Any, label: str) -> tp.Any:
        if not path.exists():
            return default
        with self._lock:
            try:
                return json.loads(path.read_text(encoding="utf-8")).get(field_name, default)
            except Exception as exc:
                logger.error(f"Failed to load {label}: {exc}")
                return default

    def save_keys(self, keys: dict[str, ApiKeyMetadata]) -> None:
        """Atomically persist API key metadata to ``keys.json`` (retaining ``keys.bak``)."""
        with self._lock:
            keys_data = {hashed: meta.to_storage_dict() for hashed, meta in keys.items()}
            self._save_payload_unlocked(self.keys_file, {"total_keys": len(keys_data), "keys": keys_data}, "keys")
            self._dirty, self._last_save = False, time.time()
            logger.info(f"Saved {len(keys_data)} API keys to disk")

    def load_keys(self) -> dict[str, ApiKeyMetadata]:
        """Load API key metadata from ``keys.json``, recovering from ``keys.bak`` if needed."""
        if not self.keys_file.exists() and not self.keys_file.with_suffix(".bak").exists():
            return {}
        with self._lock:
            keys, ok = read_json_with_backup(
                self.keys_file,
                append_suffix=False,
                restore_primary=True,
                validator=lambda raw: {h: self._deserialize_key_metadata(v) for h, v in raw.get("keys", {}).items()},
                log=logger,
            )
            return keys if ok and isinstance(keys, dict) else {}

    def save_audit_logs(self, logs: list[AuditLogEntry]) -> None:
        """Atomically persist audit log entries to ``audit_logs.json``."""
        with self._lock:
            logs_data = [entry.as_dict() for entry in logs]
            self._save_payload_unlocked(
                self.audit_logs_file, {"total_logs": len(logs_data), "logs": logs_data}, "audit logs"
            )

    def load_audit_logs(self) -> list[AuditLogEntry]:
        """Load persisted audit log entries from ``audit_logs.json``."""
        raw_logs = self._load_field(self.audit_logs_file, "logs", [], "audit logs")
        try:
            return [AuditLogEntry.from_dict(item) for item in raw_logs]
        except Exception as exc:
            logger.error(f"Failed to parse audit logs: {exc}")
            return []

    def save_usage_stats(self, stats: dict[str, tp.Any]) -> None:
        """Atomically persist aggregated usage statistics to ``usage_stats.json``."""
        with self._lock:
            self._save_payload_unlocked(self.stats_file, {"stats": stats}, "usage stats")

    def load_usage_stats(self) -> dict[str, tp.Any]:
        """Load aggregated usage statistics from ``usage_stats.json``."""
        return self._load_field(self.stats_file, "stats", {}, "usage stats")

    def _deserialize_key_metadata(self, data: dict[str, tp.Any]) -> ApiKeyMetadata:
        return ApiKeyMetadata.from_dict(data, require_hashed_key=True)

    def mark_dirty(self) -> None:
        """Mark the in-memory state as needing a flush to disk."""
        self._dirty = True

    def should_auto_save(self) -> bool:
        """Whether auto-save is enabled, state is dirty, and ``save_interval`` has elapsed."""
        return self.auto_save and self._dirty and (time.time() - self._last_save) >= self.save_interval

    def clear_all(self) -> None:
        """Delete all stored auth files, backups, and temp files under ``storage_dir``."""
        with self._lock:
            for file_path in (self.keys_file, self.audit_logs_file, self.stats_file):
                for stored_path in (file_path, file_path.with_suffix(".bak"), file_path.with_suffix(".tmp")):
                    stored_path.unlink(missing_ok=True)
            self._dirty = False
