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

"""ZMQ REQ-socket client for the Responses API state store worker."""

from __future__ import annotations

import typing as tp

from easydel.workers._zmq_rpc import ZmqRpcClient


class ResponseStoreWorkerClient(ZmqRpcClient):
    """Thread-safe ZMQ REQ client for the Responses API state store worker."""

    def __init__(self, endpoint: str):
        """Connect a REQ socket to the response store worker at ``endpoint``."""
        super().__init__(endpoint, worker_name="Response store worker")

    def get_response(self, response_id: str) -> dict[str, tp.Any] | None:
        """Retrieve a response record by ID, or ``None`` if not found."""
        record = self._call("get_response", response_id=response_id).get("record")
        return tp.cast(dict[str, tp.Any], record) if isinstance(record, dict) else None

    def put_response(self, response_id: str, record: dict[str, tp.Any]) -> None:
        """Store or update a response record in the remote store."""
        self._call("put_response", response_id=response_id, record=record)

    def delete_response(self, response_id: str) -> bool:
        """Delete a response record from the remote store."""
        return bool(self._call("delete_response", response_id=response_id).get("success"))

    def get_conversation(self, conversation_id: str) -> list[dict[str, tp.Any]] | None:
        """Retrieve a conversation history by ID, or ``None`` if not found."""
        history = self._call("get_conversation", conversation_id=conversation_id).get("history")
        return tp.cast(list[dict[str, tp.Any]], history) if isinstance(history, list) else None

    def put_conversation(self, conversation_id: str, history: list[dict[str, tp.Any]]) -> None:
        """Store or update a conversation history in the remote store."""
        self._call("put_conversation", conversation_id=conversation_id, history=history)

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation record from the remote store."""
        return bool(self._call("delete_conversation", conversation_id=conversation_id).get("success"))

    def stats(self) -> dict[str, tp.Any]:
        """Retrieve store statistics from the remote worker."""
        stats = self._call("stats").get("stats")
        return tp.cast(dict[str, tp.Any], stats) if isinstance(stats, dict) else {}
