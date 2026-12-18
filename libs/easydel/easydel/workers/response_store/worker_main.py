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

"""Subprocess entry point for the Responses API state store ZMQ worker."""

from __future__ import annotations

import argparse
import os
import typing as tp
from pathlib import Path

from easydel.workers._zmq_rpc import dispatch_rpc_command, serve_zmq_rpc_worker
from easydel.workers.loggers import get_logger

from .file_store import FileResponseStore

logger = get_logger("ResponseStoreWorker")
_StoreCommandHandler = tp.Callable[[FileResponseStore, dict[str, tp.Any]], dict[str, tp.Any]]


def _str_id(message: dict[str, tp.Any], field: str) -> str:
    value = message.get(field)
    return str(value) if value is not None else ""


_STORE_COMMAND_HANDLERS: dict[str, _StoreCommandHandler] = {
    "get_response": lambda s, m: {"status": "ok", "record": s.get_response(_str_id(m, "response_id"))},
    "put_response": lambda s, m: (
        s.put_response(_str_id(m, "response_id"), m["record"] if isinstance(m.get("record"), dict) else {}),
        {"status": "ok"},
    )[1],
    "delete_response": lambda s, m: {"status": "ok", "success": s.delete_response(_str_id(m, "response_id"))},
    "get_conversation": lambda s, m: {"status": "ok", "history": s.get_conversation(_str_id(m, "conversation_id"))},
    "put_conversation": lambda s, m: (
        s.put_conversation(_str_id(m, "conversation_id"), m["history"] if isinstance(m.get("history"), list) else []),
        {"status": "ok"},
    )[1],
    "delete_conversation": lambda s, m: {
        "status": "ok",
        "success": s.delete_conversation(_str_id(m, "conversation_id")),
    },
    "stats": lambda s, _m: {"status": "ok", "stats": s.stats()},
    "shutdown": lambda _s, _m: {"status": "ok"},
}


def _dispatch_command(store: FileResponseStore, message: dict[str, tp.Any]) -> tuple[dict[str, tp.Any], bool]:
    """Dispatch one wire command against ``store`` and return ``(reply, should_stop)``."""
    return dispatch_rpc_command(_STORE_COMMAND_HANDLERS, store, message)


def _worker(
    *,
    endpoint: str,
    storage_dir: str | None,
    max_stored_responses: int,
    max_stored_conversations: int,
    compression_level: int,
) -> None:
    """Run the response-store ZMQ REQ/REP loop until ``shutdown`` arrives."""
    store = FileResponseStore(
        storage_dir or str(Path.home() / ".cache" / "easydel-response-store"),
        max_stored_responses=max_stored_responses,
        max_stored_conversations=max_stored_conversations,
        compression_level=compression_level,
    )
    serve_zmq_rpc_worker(
        endpoint,
        _STORE_COMMAND_HANDLERS,
        store,
        on_close=store.close,
        log=logger,
        worker_name="response store",
        log_traceback=True,
    )


_response_store_worker = _worker


def main() -> None:
    """CLI entry point: parse arguments, isolate JAX to CPU, and serve the store loop."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--storage-dir", default=None)
    parser.add_argument("--max-stored-responses", type=int, default=10_000)
    parser.add_argument("--max-stored-conversations", type=int, default=1_000)
    parser.add_argument("--compression-level", type=int, default=3)
    args = parser.parse_args()
    for k, v in (
        ("JAX_PLATFORMS", "cpu"),
        ("XLA_PYTHON_CLIENT_PREALLOCATE", "false"),
        ("ENABLE_DISTRIBUTED_INIT", "0"),
        ("PYTHONUNBUFFERED", "1"),
    ):
        os.environ.setdefault(k, v)
    _worker(
        endpoint=args.endpoint,
        storage_dir=args.storage_dir,
        max_stored_responses=args.max_stored_responses,
        max_stored_conversations=args.max_stored_conversations,
        compression_level=args.compression_level,
    )


if __name__ == "__main__":
    main()
