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

"""Lifecycle manager for the eSurge auth ZeroMQ worker subprocess."""

from __future__ import annotations

import subprocess
import sys

from easydel.workers._zmq_rpc import ZmqWorkerSupervisor, supervisor_attr
from easydel.workers.loggers import get_logger

from .zmq_client import AuthWorkerClient

logger = get_logger(__name__)

_WORKER_MAIN_MODULE = "easydel.workers.esurge.auth.worker_main"


class AuthWorkerManager:
    """Spawn and supervise the eSurge auth ZMQ worker subprocess and client."""

    _auth_client = supervisor_attr("client")
    _auth_process = supervisor_attr("process")
    _auth_owned = supervisor_attr("owned")
    _auth_endpoint = supervisor_attr("endpoint")

    def __init__(
        self,
        *,
        require_api_key: bool = False,
        admin_key: str | None = None,
        enable_audit_logging: bool = True,
        max_audit_entries: int = 10000,
        storage_dir: str | None = None,
        enable_persistence: bool = True,
        auto_save_interval: float = 60.0,
        startup_timeout: float = 30.0,
        ipc_dir: str | None = None,
    ) -> None:
        """Store auth worker configuration without spawning until :meth:`start`."""
        self._require_api_key = require_api_key
        self._admin_key = admin_key
        self._enable_audit_logging = enable_audit_logging
        self._max_audit_entries = max_audit_entries
        self._storage_dir = storage_dir
        self._enable_persistence = enable_persistence
        self._auto_save_interval = auto_save_interval
        self._supervisor: ZmqWorkerSupervisor[AuthWorkerClient] = ZmqWorkerSupervisor(
            worker_name="auth",
            ipc_prefix="auth",
            startup_timeout=startup_timeout,
            ipc_dir=ipc_dir,
            use_finalizer=True,
            log=logger,
        )

    @property
    def auth_endpoint(self) -> str | None:
        """Return the ZMQ endpoint of the running auth worker, or ``None``."""
        return self._supervisor.endpoint

    @property
    def auth_client(self) -> AuthWorkerClient | None:
        """Return the connected :class:`AuthWorkerClient`, or ``None``."""
        return self._supervisor.client

    def start(self, *, auth_endpoint: str | None = None) -> AuthWorkerClient:
        """Spawn (or attach to) the auth worker and return a connected client."""
        return self._supervisor.start(
            endpoint=auth_endpoint,
            spawn_fn=self._spawn_auth_worker,
            client_factory=AuthWorkerClient,
            owner=self,
            already_started_msg="Auth worker has already started.",
        )

    def shutdown(self) -> None:
        """Shut down the auth worker (if owned) and release all resources."""
        self._supervisor.shutdown()

    def _spawn_auth_worker(self, endpoint: str) -> subprocess.Popen:
        cmd = [sys.executable, "-m", _WORKER_MAIN_MODULE, "--endpoint", endpoint]
        if self._require_api_key:
            cmd.append("--require-api-key")
        if self._admin_key is not None:
            cmd.append("--admin-key-stdin")
        cmd.append("--enable-audit-logging" if self._enable_audit_logging else "--disable-audit-logging")
        if self._max_audit_entries:
            cmd.extend(["--max-audit-entries", str(self._max_audit_entries)])
        if self._storage_dir:
            cmd.extend(["--storage-dir", self._storage_dir])
        cmd.append("--enable-persistence" if self._enable_persistence else "--disable-persistence")
        if self._auto_save_interval:
            cmd.extend(["--auto-save-interval", str(self._auto_save_interval)])
        # Pass bootstrap admin secret over a private pipe; never log argv.
        return self._supervisor.spawn(cmd, stdin_payload=self._admin_key, log_command=False, endpoint=endpoint)

    def _terminate_process(self) -> None:
        self._supervisor.terminate_process()
