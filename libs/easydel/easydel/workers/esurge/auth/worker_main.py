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

"""Subprocess entry point for the eSurge auth ZMQ worker."""

from __future__ import annotations

import argparse
import os
import sys
import typing as tp

from easydel.workers._zmq_rpc import dispatch_rpc_command, serve_zmq_rpc_worker
from easydel.workers.loggers import get_logger

from .auth_manager import EnhancedApiKeyManager
from .auth_models import ApiKeyMetadata, ApiKeyRole

logger = get_logger("AuthWorker")
_AuthCommandHandler = tp.Callable[[EnhancedApiKeyManager, dict[str, tp.Any]], dict[str, tp.Any]]
_GEN_OPT = ("description", "created_by", "expires_in_days", "rate_limits", "quota", "permissions", "tags", "metadata")
_UPD_OPT = (
    "name",
    "description",
    "role",
    "expires_in_days",
    "rate_limits",
    "quota",
    "permissions",
    "tags",
    "metadata",
    "updated_by",
    "clear_expiry",
)
_AUTHZ_OPT = ("ip_address", "endpoint", "model", "requested_tokens", "reservation_id")


def _pick(msg: dict[str, tp.Any], keys: tuple[str, ...]) -> dict[str, tp.Any]:
    return {k: msg[k] for k in keys if k in msg}


def _meta(metadata: ApiKeyMetadata | None) -> dict[str, tp.Any] | None:
    return metadata.as_dict(include_sensitive=False) if metadata is not None else None


def _key_action(method: str, actor_key: str) -> _AuthCommandHandler:
    return lambda mgr, m: {"status": "ok", "success": getattr(mgr, method)(m["key_id"], m.get(actor_key))}


def _handle_generate_api_key(mgr: EnhancedApiKeyManager, m: dict[str, tp.Any]) -> dict[str, tp.Any]:
    raw_key, metadata = mgr.generate_api_key(name=m["name"], role=m.get("role") or ApiKeyRole.USER, **_pick(m, _GEN_OPT))
    return {"status": "ok", "raw_key": raw_key, "metadata": _meta(metadata)}


def _handle_authorize_request(mgr: EnhancedApiKeyManager, m: dict[str, tp.Any]) -> dict[str, tp.Any]:
    metadata = mgr.authorize_request(
        raw_key=m["raw_key"],
        stream=bool(m.get("stream", False)),
        uses_tools=bool(m.get("uses_tools", False)),
        **_pick(m, _AUTHZ_OPT),
    )
    return {"status": "ok", "metadata": _meta(metadata)}


def _handle_rotate_key(mgr: EnhancedApiKeyManager, m: dict[str, tp.Any]) -> dict[str, tp.Any]:
    result = mgr.rotate_key(key_id=m["key_id"], rotated_by=m.get("rotated_by"))
    if result is None:
        return {"status": "ok", "raw_key": None, "metadata": None}
    return {"status": "ok", "raw_key": result[0], "metadata": _meta(result[1])}


_AUTH_COMMAND_HANDLERS: dict[str, _AuthCommandHandler] = {
    "generate_api_key": _handle_generate_api_key,
    "validate_key": lambda mgr, m: {"status": "ok", "metadata": _meta(mgr.validate_key(m["raw_key"]))},
    "authorize_request": _handle_authorize_request,
    "record_usage": lambda mgr, m: (
        mgr.record_usage(m["raw_key"], m["prompt_tokens"], m["completion_tokens"], m.get("reservation_id")),
        {"status": "ok"},
    )[1],
    "release_reservation": lambda mgr, m: {
        "status": "ok",
        "success": mgr.release_reservation(m.get("raw_key"), m.get("reservation_id")),
    },
    "flush": lambda mgr, _m: (mgr.flush(), {"status": "ok"})[1],
    "revoke_key": _key_action("revoke_key", "revoked_by"),
    "suspend_key": _key_action("suspend_key", "suspended_by"),
    "reactivate_key": _key_action("reactivate_key", "reactivated_by"),
    "delete_key": _key_action("delete_key", "deleted_by"),
    "get_key_by_id": lambda mgr, m: {"status": "ok", "metadata": _meta(mgr.get_key_by_id(m["key_id"]))},
    "list_keys": lambda mgr, m: {
        "status": "ok",
        "keys": [_meta(k) for k in mgr.list_keys(m.get("role"), m.get("status"), m.get("tags"))],
    },
    "update_key": lambda mgr, m: {"status": "ok", "success": mgr.update_key(m["key_id"], **_pick(m, _UPD_OPT))},
    "rotate_key": _handle_rotate_key,
    "get_audit_logs": lambda mgr, m: {
        "status": "ok",
        "logs": [e.as_dict() for e in mgr.get_audit_logs(m.get("limit", 100), m.get("key_id"), m.get("action"))],
    },
    "get_statistics": lambda mgr, _m: {"status": "ok", "statistics": mgr.get_statistics()},
    "shutdown": lambda mgr, _m: (mgr.close(), {"status": "ok"})[1],
}


def _dispatch_command(auth_manager: EnhancedApiKeyManager, message: dict[str, tp.Any]) -> tuple[dict[str, tp.Any], bool]:
    """Dispatch one wire command against ``auth_manager`` and return ``(reply, should_stop)``."""
    return dispatch_rpc_command(_AUTH_COMMAND_HANDLERS, auth_manager, message)


def _auth_worker(
    endpoint: str,
    require_api_key: bool,
    admin_key: str | None,
    enable_audit_logging: bool,
    max_audit_entries: int,
    storage_dir: str | None,
    enable_persistence: bool,
    auto_save_interval: float,
) -> None:
    """Run the auth worker REQ/REP loop until a ``shutdown`` command arrives."""
    auth_manager = EnhancedApiKeyManager(
        require_api_key=require_api_key,
        admin_key=admin_key,
        enable_audit_logging=enable_audit_logging,
        max_audit_entries=max_audit_entries,
        storage_dir=storage_dir,
        enable_persistence=enable_persistence,
        auto_save=enable_persistence,
        save_interval=auto_save_interval,
    )
    closed = False

    def _close_once() -> None:
        nonlocal closed
        if not closed:
            closed = True
            auth_manager.close()

    handlers = {**_AUTH_COMMAND_HANDLERS, "shutdown": lambda _mgr, _m: (_close_once(), {"status": "ok"})[1]}
    serve_zmq_rpc_worker(endpoint, handlers, auth_manager, on_close=_close_once, log=logger, worker_name="auth")


def main() -> None:
    """CLI entry point: parse arguments, isolate JAX to CPU, and serve the auth loop."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--require-api-key", action="store_true")
    admin_group = parser.add_mutually_exclusive_group()
    admin_group.add_argument("--admin-key", default=None)
    admin_group.add_argument("--admin-key-stdin", action="store_true")
    for flag, dest in (("audit-logging", "enable_audit_logging"), ("persistence", "enable_persistence")):
        group = parser.add_mutually_exclusive_group()
        group.add_argument(f"--enable-{flag}", dest=dest, action="store_true")
        group.add_argument(f"--disable-{flag}", dest=dest, action="store_false")
    parser.add_argument("--max-audit-entries", type=int, default=10000)
    parser.add_argument("--storage-dir", default=None)
    parser.add_argument("--auto-save-interval", type=float, default=60.0)
    parser.set_defaults(enable_audit_logging=True, enable_persistence=True)
    args = parser.parse_args()

    for k, v in (("JAX_PLATFORMS", "cpu"), ("XLA_PYTHON_CLIENT_PREALLOCATE", "false"), ("ENABLE_DISTRIBUTED_INIT", "0")):
        os.environ.setdefault(k, v)
    _auth_worker(
        endpoint=args.endpoint,
        require_api_key=args.require_api_key,
        admin_key=sys.stdin.read() if args.admin_key_stdin else args.admin_key,
        enable_audit_logging=args.enable_audit_logging,
        max_audit_entries=args.max_audit_entries,
        storage_dir=args.storage_dir,
        enable_persistence=args.enable_persistence,
        auto_save_interval=args.auto_save_interval,
    )


if __name__ == "__main__":
    main()
