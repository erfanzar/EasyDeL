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

"""Subprocess entry point for the Responses API state store ZMQ worker.

Wraps :class:`FileResponseStore` behind a ZMQ ``REP`` socket so multiple
API server processes can share ``response_id`` and ``conversation_id``
records. Dispatches one command per request (``get_response``,
``put_response``, ``delete_response`` and the conversation
counterparts, plus ``stats`` and ``shutdown``) and serialises the
backing store's results as plain dicts.

Errors raised inside the store are caught and forwarded as
``{"status": "error", "message": ...}`` so the client side can re-raise
them as :class:`RuntimeError` without taking the whole worker process
down.

Invocation:
    The script is invoked via ``python -m
    easydel.workers.response_store.worker_main`` with the following
    CLI options::

        --endpoint <zmq-endpoint>           (required)
        --storage-dir <path>                (default: ~/.cache/easydel-response-store)
        --max-stored-responses <int>        (default 10_000)
        --max-stored-conversations <int>    (default 1_000)
        --compression-level <int>           (default 3, 0=disable, 9=max)

    Before importing JAX-aware modules ``main()`` forces a CPU-only
    placement so the store worker never competes with the model
    workers for accelerators.
"""

from __future__ import annotations

import argparse
import os
import traceback
import typing as tp
from pathlib import Path

import zmq

from easydel.workers.loggers import get_logger

from .file_store import FileResponseStore

logger = get_logger("ResponseStoreWorker")

_StoreCommandHandler = tp.Callable[[FileResponseStore, dict[str, tp.Any]], dict[str, tp.Any]]


def _str_id(message: dict[str, tp.Any], field: str) -> str:
    value = message.get(field)
    return str(value) if value is not None else ""


def _handle_get_response(store: FileResponseStore, message: dict[str, tp.Any]) -> dict[str, tp.Any]:
    return {"status": "ok", "record": store.get_response(_str_id(message, "response_id"))}


def _handle_put_response(store: FileResponseStore, message: dict[str, tp.Any]) -> dict[str, tp.Any]:
    record = message.get("record")
    if not isinstance(record, dict):
        record = {}
    store.put_response(_str_id(message, "response_id"), tp.cast(dict[str, tp.Any], record))
    return {"status": "ok"}


def _handle_delete_response(store: FileResponseStore, message: dict[str, tp.Any]) -> dict[str, tp.Any]:
    return {"status": "ok", "success": store.delete_response(_str_id(message, "response_id"))}


def _handle_get_conversation(store: FileResponseStore, message: dict[str, tp.Any]) -> dict[str, tp.Any]:
    return {"status": "ok", "history": store.get_conversation(_str_id(message, "conversation_id"))}


def _handle_put_conversation(store: FileResponseStore, message: dict[str, tp.Any]) -> dict[str, tp.Any]:
    history = message.get("history")
    if not isinstance(history, list):
        history = []
    store.put_conversation(_str_id(message, "conversation_id"), tp.cast(list[dict[str, tp.Any]], history))
    return {"status": "ok"}


def _handle_delete_conversation(store: FileResponseStore, message: dict[str, tp.Any]) -> dict[str, tp.Any]:
    return {"status": "ok", "success": store.delete_conversation(_str_id(message, "conversation_id"))}


def _handle_stats(store: FileResponseStore, _message: dict[str, tp.Any]) -> dict[str, tp.Any]:
    return {"status": "ok", "stats": store.stats()}


def _handle_shutdown(_store: FileResponseStore, _message: dict[str, tp.Any]) -> dict[str, tp.Any]:
    return {"status": "ok"}


_STORE_COMMAND_HANDLERS: dict[str, _StoreCommandHandler] = {
    "get_response": _handle_get_response,
    "put_response": _handle_put_response,
    "delete_response": _handle_delete_response,
    "get_conversation": _handle_get_conversation,
    "put_conversation": _handle_put_conversation,
    "delete_conversation": _handle_delete_conversation,
    "stats": _handle_stats,
    "shutdown": _handle_shutdown,
}


def _dispatch_command(
    store: FileResponseStore,
    message: dict[str, tp.Any],
) -> tuple[dict[str, tp.Any], bool]:
    """Dispatch one wire command against ``store`` and return ``(reply, should_stop)``."""
    cmd = message.get("cmd")
    handler = _STORE_COMMAND_HANDLERS.get(cmd) if isinstance(cmd, str) else None
    if handler is None:
        return {"status": "error", "message": f"Unknown cmd {cmd}"}, False
    return handler(store, message), cmd == "shutdown"


def _worker(
    *,
    endpoint: str,
    storage_dir: str | None,
    max_stored_responses: int,
    max_stored_conversations: int,
    compression_level: int,
) -> None:
    """Run the store worker REQ/REP loop until ``shutdown`` arrives.

    Constructs a single :class:`FileResponseStore`, binds a ZMQ
    ``REP`` socket on ``endpoint``, then serves one Pyobj-encoded
    command per iteration. Each incoming message must be a dict with
    a ``cmd`` key. Supported commands:

    * ``get_response`` / ``put_response`` / ``delete_response`` —
      retrieve, write, or remove a response record by
      ``response_id``.
    * ``get_conversation`` / ``put_conversation`` /
      ``delete_conversation`` — same for conversation histories.
    * ``stats`` — return :meth:`FileResponseStore.stats`.
    * ``shutdown`` — break the loop after replying ``ok``.

    Exceptions raised by the store are caught, logged with their
    traceback, and forwarded to the client as
    ``{"status": "error", "message": str(exc)}`` so the worker stays
    alive across transient I/O failures.

    Args:
        endpoint: ZMQ endpoint to bind to (e.g.
            ``ipc:///tmp/store.sock``).
        storage_dir: Filesystem location for persistent records;
            ``None`` falls back to ``~/.cache/easydel-response-store``.
        max_stored_responses: LRU capacity for response records;
            ``0`` disables response storage entirely.
        max_stored_conversations: LRU capacity for conversation
            records; ``0`` disables conversation storage entirely.
        compression_level: zlib compression level for record blobs
            (``0`` disables, ``9`` is max).
    """
    if storage_dir is None:
        storage_dir = str(Path.home() / ".cache" / "easydel-response-store")
    store = FileResponseStore(
        storage_dir,
        max_stored_responses=max_stored_responses,
        max_stored_conversations=max_stored_conversations,
        compression_level=compression_level,
    )

    ctx = zmq.Context()
    socket = ctx.socket(zmq.REP)
    socket.bind(endpoint)
    logger.info(f"Response store worker bound to {endpoint}")

    try:
        while True:
            message = socket.recv_pyobj()

            try:
                response, should_stop = _dispatch_command(store, message)
                socket.send_pyobj(response)
                if should_stop:
                    break

            except Exception as exc:
                logger.error(f"Response store worker error: {exc}")
                logger.error(traceback.format_exc())
                socket.send_pyobj({"status": "error", "message": str(exc)})

    finally:
        store.close()
        socket.close(0)
        ctx.term()


def main() -> None:
    """CLI entry point: parse arguments, force CPU JAX, run the loop.

    Parses ``sys.argv`` for the worker configuration described in the
    module docstring, sets ``JAX_PLATFORMS=cpu`` (plus
    ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` and
    ``ENABLE_DISTRIBUTED_INIT=0``) so spawning this script never
    competes with the model workers for accelerators, then hands off
    to :func:`_worker`. Intended to be invoked as a subprocess by
    :class:`ResponseStoreWorkerManager`.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--storage-dir", default=None)
    parser.add_argument("--max-stored-responses", type=int, default=10_000)
    parser.add_argument("--max-stored-conversations", type=int, default=1_000)
    parser.add_argument("--compression-level", type=int, default=3)
    args = parser.parse_args()

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("ENABLE_DISTRIBUTED_INIT", "0")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    _worker(
        endpoint=args.endpoint,
        storage_dir=args.storage_dir,
        max_stored_responses=args.max_stored_responses,
        max_stored_conversations=args.max_stored_conversations,
        compression_level=args.compression_level,
    )


if __name__ == "__main__":
    main()
