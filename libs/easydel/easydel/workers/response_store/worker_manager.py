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

"""Lifecycle manager for the Responses store ZeroMQ worker."""

from __future__ import annotations

import subprocess
import sys

from easydel.workers._zmq_rpc import ZmqWorkerSupervisor, supervisor_attr
from easydel.workers.loggers import get_logger

from .zmq_client import ResponseStoreWorkerClient

logger = get_logger(__name__)

_WORKER_MAIN_MODULE = "easydel.workers.response_store.worker_main"


class ResponseStoreWorkerManager:
    """Spawn and manage a response store ZMQ worker subprocess and client."""

    _client = supervisor_attr("client")
    _process = supervisor_attr("process")
    _owned = supervisor_attr("owned")
    _endpoint = supervisor_attr("endpoint")

    def __init__(
        self,
        *,
        storage_dir: str | None = None,
        max_stored_responses: int = 10_000,
        max_stored_conversations: int = 1_000,
        compression_level: int = 3,
        startup_timeout: float = 30.0,
        ipc_dir: str | None = None,
    ) -> None:
        """Configure the response store worker without spawning it until :meth:`start`."""
        self._storage_dir = storage_dir
        self._max_stored_responses = max_stored_responses
        self._max_stored_conversations = max_stored_conversations
        self._compression_level = compression_level
        self._supervisor: ZmqWorkerSupervisor[ResponseStoreWorkerClient] = ZmqWorkerSupervisor(
            worker_name="response store",
            ipc_prefix="responses",
            startup_timeout=startup_timeout,
            ipc_dir=ipc_dir,
            use_finalizer=True,
            log=logger,
        )

    @property
    def endpoint(self) -> str | None:
        """Return the ZMQ endpoint of the running worker, or ``None``."""
        return self._supervisor.endpoint

    @property
    def client(self) -> ResponseStoreWorkerClient | None:
        """Return the connected :class:`ResponseStoreWorkerClient`, or ``None``."""
        return self._supervisor.client

    def start(self, *, endpoint: str | None = None) -> ResponseStoreWorkerClient:
        """Start (or attach to) the response store worker and return a connected client."""
        return self._supervisor.start(
            endpoint=endpoint,
            spawn_fn=self._spawn_worker,
            client_factory=ResponseStoreWorkerClient,
            owner=self,
            already_started_msg="Response store worker has already started.",
        )

    def shutdown(self) -> None:
        """Shut down the worker (if owned) and release all resources."""
        self._supervisor.shutdown()

    def _spawn_worker(self, endpoint: str) -> subprocess.Popen:
        cmd = [
            sys.executable,
            "-m",
            _WORKER_MAIN_MODULE,
            "--endpoint",
            endpoint,
            "--max-stored-responses",
            str(int(self._max_stored_responses)),
            "--max-stored-conversations",
            str(int(self._max_stored_conversations)),
            "--compression-level",
            str(int(self._compression_level)),
        ]
        if self._storage_dir:
            cmd.extend(["--storage-dir", self._storage_dir])
        return self._supervisor.spawn(cmd, log_command=True)
