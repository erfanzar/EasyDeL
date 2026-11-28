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

"""Unit tests for shared worker IPC utilities, ApiKeyMetadata deserialization, and command dispatch."""

from __future__ import annotations

import os
import time

import pytest
from easydel.workers import _ipc_utils
from easydel.workers.esurge.auth import (
    ApiKeyMetadata,
    ApiKeyRole,
    ApiKeyStatus,
    AuthWorkerClient,
    EnhancedApiKeyManager,
)
from easydel.workers.esurge.auth.auth_storage import AuthStorage
from easydel.workers.esurge.auth.worker_main import (
    _AUTH_COMMAND_HANDLERS,
)
from easydel.workers.esurge.auth.worker_main import (
    _dispatch_command as dispatch_auth_command,
)
from easydel.workers.response_store.file_store import FileResponseStore
from easydel.workers.response_store.worker_main import (
    _STORE_COMMAND_HANDLERS,
)
from easydel.workers.response_store.worker_main import (
    _dispatch_command as dispatch_store_command,
)

pytestmark = pytest.mark.cpu_ok


def test_make_ipc_endpoint_respects_short_dir(tmp_path):
    short_dir = tmp_path / "ipc"
    endpoint = _ipc_utils.make_ipc_endpoint(str(short_dir), "auth", max_len=512)
    assert endpoint.startswith(f"ipc://{short_dir}/easydel_auth_")
    assert endpoint.endswith(".sock")
    assert short_dir.is_dir()


def test_make_ipc_endpoint_guards_long_dir_and_falls_back_within_limit(tmp_path):
    # Simulate a macOS /var/folders/... style directory that exceeds zmq.IPC_PATH_MAX_LEN.
    long_dir = tmp_path / ("segment_" * 14)
    limit = _ipc_utils.ipc_path_max_len()

    endpoint = _ipc_utils.make_ipc_endpoint(str(long_dir), "responses", max_len=limit)
    assert endpoint.startswith("ipc://")
    socket_path = endpoint[len("ipc://") :]
    assert len(socket_path.encode("utf-8")) <= limit
    assert os.path.isdir(os.path.dirname(socket_path))


def test_make_ipc_endpoint_shortens_filename_before_failing_and_rejects_impossible_limit(tmp_path):
    # Tight limit that only fits one of the compact filename templates under /tmp.
    endpoint = _ipc_utils.make_ipc_endpoint(str(tmp_path / ("deep_" * 16)), "tokenizer", max_len=24)
    socket_path = endpoint[len("ipc://") :]
    assert len(socket_path.encode("utf-8")) <= 24

    with pytest.raises(ValueError, match="Cannot construct an IPC socket path"):
        _ipc_utils.make_ipc_endpoint(str(tmp_path), "auth", max_len=4)


def test_default_ipc_dir_falls_back_to_tmp_when_tempdir_is_too_long(monkeypatch):
    long_tempdir = "/var/folders/ab/cdefghijklmnopqrstuvwxyz0123456789/T/very_deep_subdir"
    monkeypatch.setattr(_ipc_utils.tempfile, "gettempdir", lambda: long_tempdir)
    monkeypatch.setattr(_ipc_utils, "_is_writable_dir", lambda path: path == "/tmp")

    resolved = _ipc_utils.default_ipc_dir(probe_prefix="responses", max_len=103)
    assert resolved == "/tmp"


def test_unlink_ipc_file_and_build_cpu_worker_env(tmp_path):
    sock_file = tmp_path / "worker.sock"
    sock_file.write_text("")
    _ipc_utils.unlink_ipc_file(f"ipc://{sock_file}")
    assert not sock_file.exists()

    # Missing files, None, and non-IPC endpoints are safe no-ops.
    _ipc_utils.unlink_ipc_file(f"ipc://{sock_file}")
    _ipc_utils.unlink_ipc_file("tcp://127.0.0.1:5555")
    _ipc_utils.unlink_ipc_file(None)

    base = {"CUSTOM_FLAG": "keep"}
    env = _ipc_utils.build_cpu_worker_env(base)
    assert env["CUSTOM_FLAG"] == "keep"
    assert env["JAX_PLATFORMS"] == "cpu"
    assert env["JAX_PLATFORM_NAME"] == "cpu"
    assert env["ENABLE_DISTRIBUTED_INIT"] == "0"
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert "JAX_PLATFORMS" not in base


def test_api_key_metadata_from_dict_consistent_between_storage_and_zmq_client(tmp_path):
    expected_month = time.localtime().tm_mon
    base_payload = {
        "key_id": "key_1234",
        "key_prefix": "sk-1234...",
        "hashed_key": "deadbeef",
        "name": "svc",
        "role": ApiKeyRole.USER.value,
        "status": ApiKeyStatus.ACTIVE.value,
        "created_at": 1700000000.0,
        "rate_limits": {"requests_per_minute": 42},
        "quota": {"max_total_tokens": 1000},
        "permissions": {"enable_streaming": False},
        "tags": ["prod"],
        "metadata": {"team": "core"},
    }

    storage = AuthStorage(storage_dir=tmp_path)
    from_storage = storage._deserialize_key_metadata(base_payload)

    wire_payload = {k: v for k, v in base_payload.items() if k != "hashed_key"}
    from_wire = AuthWorkerClient._deserialize_metadata(object(), wire_payload)

    assert from_storage.last_reset_month == expected_month
    assert from_wire.last_reset_month == expected_month
    assert from_storage.rate_limits.requests_per_minute == 42
    assert from_wire.rate_limits.requests_per_minute == 42
    assert from_storage.quota.max_total_tokens == 1000
    assert from_wire.quota.max_total_tokens == 1000
    assert from_storage.permissions.enable_streaming is False
    assert from_wire.permissions.enable_streaming is False
    assert from_storage.hashed_key == "deadbeef"
    assert from_wire.hashed_key == ""

    explicit = ApiKeyMetadata.from_dict({**wire_payload, "last_reset_month": 3})
    assert explicit.last_reset_month == 3

    with pytest.raises(KeyError):
        ApiKeyMetadata.from_dict(wire_payload, require_hashed_key=True)


def test_auth_worker_dispatch_table_lifecycle_and_errors():
    mgr = EnhancedApiKeyManager(enable_persistence=False)

    reply, stop = dispatch_auth_command(
        mgr,
        {"cmd": "generate_api_key", "name": "dispatch-test", "role": ApiKeyRole.USER},
    )
    assert not stop
    assert reply["status"] == "ok"
    raw_key = reply["raw_key"]
    key_id = reply["metadata"]["key_id"]

    reply, stop = dispatch_auth_command(mgr, {"cmd": "validate_key", "raw_key": raw_key})
    assert not stop and reply["status"] == "ok" and reply["metadata"]["key_id"] == key_id

    for cmd, actor_field, expected_status in (
        ("suspend_key", "suspended_by", ApiKeyStatus.SUSPENDED.value),
        ("reactivate_key", "reactivated_by", ApiKeyStatus.ACTIVE.value),
        ("revoke_key", "revoked_by", ApiKeyStatus.REVOKED.value),
    ):
        reply, stop = dispatch_auth_command(mgr, {"cmd": cmd, "key_id": key_id, actor_field: "admin"})
        assert not stop and reply == {"status": "ok", "success": True}
        fetched, _ = dispatch_auth_command(mgr, {"cmd": "get_key_by_id", "key_id": key_id})
        assert fetched["metadata"]["status"] == expected_status

    reply, stop = dispatch_auth_command(mgr, {"cmd": "list_keys"})
    assert not stop and len(reply["keys"]) == 1

    reply, stop = dispatch_auth_command(mgr, {"cmd": "get_statistics"})
    assert not stop and reply["status"] == "ok" and "statistics" in reply

    reply, stop = dispatch_auth_command(mgr, {"cmd": "nonexistent_cmd"})
    assert not stop and reply["status"] == "error" and "Unknown cmd" in reply["message"]

    reply, stop = dispatch_auth_command(mgr, {"cmd": "shutdown"})
    assert stop and reply == {"status": "ok"}
    assert "shutdown" in _AUTH_COMMAND_HANDLERS


def test_response_store_worker_dispatch_table_roundtrip_and_errors(tmp_path):
    store = FileResponseStore(tmp_path)
    try:
        reply, stop = dispatch_store_command(
            store, {"cmd": "put_response", "response_id": "resp_1", "record": {"text": "hi"}}
        )
        assert not stop and reply == {"status": "ok"}

        reply, stop = dispatch_store_command(store, {"cmd": "get_response", "response_id": "resp_1"})
        assert not stop and reply == {"status": "ok", "record": {"text": "hi"}}

        reply, stop = dispatch_store_command(
            store,
            {"cmd": "put_conversation", "conversation_id": "conv_1", "history": [{"role": "user", "content": "yo"}]},
        )
        assert not stop and reply == {"status": "ok"}

        reply, stop = dispatch_store_command(store, {"cmd": "get_conversation", "conversation_id": "conv_1"})
        assert not stop and reply == {"status": "ok", "history": [{"role": "user", "content": "yo"}]}

        reply, stop = dispatch_store_command(store, {"cmd": "stats"})
        assert not stop and reply["status"] == "ok"
        assert reply["stats"]["responses"] == 1
        assert reply["stats"]["conversations"] == 1

        reply, stop = dispatch_store_command(store, {"cmd": "delete_response", "response_id": "resp_1"})
        assert not stop and reply == {"status": "ok", "success": True}

        reply, stop = dispatch_store_command(store, {"cmd": "delete_conversation", "conversation_id": "conv_1"})
        assert not stop and reply == {"status": "ok", "success": True}

        reply, stop = dispatch_store_command(store, {"cmd": "bogus"})
        assert not stop and reply["status"] == "error" and "Unknown cmd" in reply["message"]

        reply, stop = dispatch_store_command(store, {"cmd": "shutdown"})
        assert stop and reply == {"status": "ok"}
        assert "shutdown" in _STORE_COMMAND_HANDLERS
    finally:
        store.close()
