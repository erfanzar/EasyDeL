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

"""LRU-bounded, file-backed persistent store for OpenAI Responses API state."""

from __future__ import annotations

import hashlib
import json
import time
import typing as tp
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from easydel.workers._zmq_rpc import atomic_write_bytes, atomic_write_json, read_json_with_backup
from easydel.workers.loggers import get_logger

logger = get_logger("ResponseStore")


@dataclass
class _Entry:
    file: str
    created_at: float
    touched_at: float


def _safe_float(value: tp.Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _validate_index(raw: tp.Any) -> dict[str, tp.Any]:
    if not isinstance(raw, dict):
        raise ValueError("Response index must be a mapping")
    return raw


class FileResponseStore:
    """File-backed LRU store for OpenAI Responses API records and conversation histories."""

    def __init__(
        self,
        storage_dir: str | Path,
        *,
        max_stored_responses: int = 10_000,
        max_stored_conversations: int = 1_000,
        compression_level: int = 3,
    ) -> None:
        """Initialize the file-backed store and hydrate its index from ``storage_dir``."""
        self.storage_dir = Path(storage_dir)
        self.responses_dir, self.conversations_dir = self.storage_dir / "responses", self.storage_dir / "conversations"
        self.index_file = self.storage_dir / "index.json"
        for directory in (self.storage_dir, self.responses_dir, self.conversations_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self._max_stored_responses = max(0, int(max_stored_responses))
        self._max_stored_conversations = max(0, int(max_stored_conversations))
        self._compression_level = max(0, min(int(compression_level), 9))
        self._responses: OrderedDict[str, _Entry] = OrderedDict()
        self._conversations: OrderedDict[str, _Entry] = OrderedDict()
        self._dirty = False
        self._load_index()
        self._evict()
        self._flush_index()
        logger.info(f"Response store initialized at: {self.storage_dir}")

    def _encode(self, obj: tp.Any) -> bytes:
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return data if self._compression_level <= 0 else zlib.compress(data, level=self._compression_level)

    @staticmethod
    def _decode(blob: bytes) -> tp.Any:
        try:
            data = zlib.decompress(blob)
        except zlib.error:
            data = blob
        return json.loads(data.decode("utf-8"))

    @staticmethod
    def _unlink_record(directory: Path, file_name: str) -> None:
        path = directory / file_name
        for target in (path, path.with_suffix(path.suffix + ".bak")):
            try:
                target.unlink(missing_ok=True)
            except Exception:
                pass

    @staticmethod
    def _hashed_file_name(key: str) -> str:
        return f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.bin"

    def _load_index(self) -> None:
        loaded_raw, _ = read_json_with_backup(
            self.index_file, append_suffix=True, restore_primary=True, validator=_validate_index
        )
        raw: dict[str, tp.Any] = loaded_raw if isinstance(loaded_raw, dict) else {}
        self._dirty = not self.index_file.exists()
        for attr, name, base_dir in (
            ("_responses", "responses", self.responses_dir),
            ("_conversations", "conversations", self.conversations_dir),
        ):
            items = tp.cast(dict[str, tp.Any], (raw.get(name) or {}).get("items") or {})
            resolved_dir = base_dir.resolve()
            entries: list[tuple[str, _Entry]] = []
            for key, meta in items.items():
                if not isinstance(meta, dict) or not isinstance(meta.get("file"), str) or not meta["file"]:
                    continue
                fname = meta["file"]
                path = base_dir / fname
                if Path(fname).name != fname or path.resolve().parent != resolved_dir or not path.is_file():
                    continue
                created = _safe_float(meta.get("created_at"), 0.0)
                entries.append((key, _Entry(fname, created, _safe_float(meta.get("touched_at"), created))))
            entries.sort(key=lambda item: item[1].touched_at)
            setattr(self, attr, OrderedDict(entries))

    def _flush_index(self) -> None:
        if not self._dirty and self.index_file.exists():
            return
        payload = {
            "version": 1,
            "saved_at": time.time(),
            **{
                name: {
                    "max": limit,
                    "items": {
                        k: {"file": e.file, "created_at": e.created_at, "touched_at": e.touched_at}
                        for k, e in store.items()
                    },
                }
                for name, store, limit in (
                    ("responses", self._responses, self._max_stored_responses),
                    ("conversations", self._conversations, self._max_stored_conversations),
                )
            },
        }
        atomic_write_json(self.index_file, payload, keep_backup=True, append_suffix=True, indent=2)
        self._dirty = False

    def _evict(self) -> None:
        for store, directory, max_items in (
            (self._responses, self.responses_dir, self._max_stored_responses),
            (self._conversations, self.conversations_dir, self._max_stored_conversations),
        ):
            if max_items == 0:
                self._dirty = self._dirty or bool(store)
                for entry in store.values():
                    self._unlink_record(directory, entry.file)
                store.clear()
            else:
                while len(store) > max_items:
                    self._unlink_record(directory, store.popitem(last=False)[1].file)
                    self._dirty = True

    def _commit_entry(
        self, store: OrderedDict[str, _Entry], key: str, file_name: str, created_at: float, now: float
    ) -> None:
        store[key] = _Entry(file=file_name, created_at=created_at, touched_at=now)
        store.move_to_end(key)
        self._dirty = True
        self._evict()
        self._flush_index()

    def _read_entry(self, store: OrderedDict[str, _Entry], directory: Path, key: str) -> tp.Any:
        entry = store.get(key) if key else None
        if entry is None:
            return None
        path = directory / entry.file
        if not path.exists():
            del store[key]
            self._dirty = True
            return None
        payload = self._decode(path.read_bytes())
        entry.touched_at = time.time()
        store.move_to_end(key)
        self._dirty = True
        return payload

    def _delete_entry(self, store: OrderedDict[str, _Entry], directory: Path, key: str) -> bool:
        entry = store.pop(key, None) if key else None
        if entry is None:
            return False
        self._unlink_record(directory, entry.file)
        self._dirty = True
        self._flush_index()
        return True

    def get_response(self, response_id: str) -> dict[str, tp.Any] | None:
        """Retrieve a stored response record by its ID, or ``None`` if not found."""
        record = self._read_entry(self._responses, self.responses_dir, response_id)
        return tp.cast(dict[str, tp.Any], record) if isinstance(record, dict) else None

    def put_response(self, response_id: str, record: dict[str, tp.Any]) -> None:
        """Store or update a response record, enforcing LRU capacity and flushing the index."""
        if not response_id or self._max_stored_responses == 0:
            return
        now, entry = time.time(), self._responses.get(response_id)
        file_name = entry.file if entry is not None else f"{response_id}.bin"
        path = self.responses_dir / file_name
        if Path(file_name).name != file_name or path.resolve().parent != self.responses_dir.resolve():
            file_name = self._hashed_file_name(response_id)
            path = self.responses_dir / file_name
        if entry is None:
            occupied = {stored.file for stored in self._responses.values()}
            stem, suffix = Path(file_name).stem, 0
            while file_name in occupied or path.exists() or path.is_symlink():
                suffix += 1
                file_name = f"{stem}-{suffix}.bin"
                path = self.responses_dir / file_name
        atomic_write_bytes(path, self._encode(record), keep_backup=False, append_suffix=True)
        self._commit_entry(self._responses, response_id, file_name, _safe_float(record.get("created_at"), now), now)

    def delete_response(self, response_id: str) -> bool:
        """Delete a response record from the store."""
        return self._delete_entry(self._responses, self.responses_dir, response_id)

    def get_conversation(self, conversation_id: str) -> list[dict[str, tp.Any]] | None:
        """Retrieve a stored conversation history by its ID, or ``None`` if not found."""
        payload = self._read_entry(self._conversations, self.conversations_dir, conversation_id)
        history = payload.get("history") if isinstance(payload, dict) else None
        return tp.cast(list[dict[str, tp.Any]], history) if isinstance(history, list) else None

    def put_conversation(self, conversation_id: str, history: list[dict[str, tp.Any]]) -> None:
        """Store or update a conversation history, enforcing LRU capacity and flushing the index."""
        if not conversation_id or self._max_stored_conversations == 0:
            return
        now, file_name = time.time(), self._hashed_file_name(conversation_id)
        atomic_write_bytes(
            self.conversations_dir / file_name,
            self._encode({"id": conversation_id, "history": history}),
            keep_backup=False,
            append_suffix=True,
        )
        entry = self._conversations.get(conversation_id)
        self._commit_entry(
            self._conversations, conversation_id, file_name, entry.created_at if entry is not None else now, now
        )

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation record from the store."""
        return self._delete_entry(self._conversations, self.conversations_dir, conversation_id)

    def stats(self) -> dict[str, tp.Any]:
        """Return counts, capacity limits, and storage directory path."""
        return {
            "responses": len(self._responses),
            "conversations": len(self._conversations),
            "max_stored_responses": self._max_stored_responses,
            "max_stored_conversations": self._max_stored_conversations,
            "storage_dir": str(self.storage_dir),
        }

    def close(self) -> None:
        """Flush the index to disk and release resources."""
        try:
            self._flush_index()
        except Exception:
            pass
