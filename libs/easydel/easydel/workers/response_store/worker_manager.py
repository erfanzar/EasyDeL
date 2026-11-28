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

"""Lifecycle manager for the Responses store ZeroMQ worker.

Spawns and supervises the subprocess that exposes
:class:`FileResponseStore` over a ZMQ REQ/REP socket. Used by API server
deployments that run multiple worker processes and need a single source
of truth for OpenAI Responses API state (``previous_response_id``,
``conversation``) shared across them.

Mirrors the structure of :class:`AuthWorkerManager`: a single
``start()`` either connects to an externally-supplied endpoint or spawns
``worker_main.py`` and polls the IPC socket file until the worker
binds, and ``shutdown()`` cleanly terminates the subprocess and removes
the ``ipc://`` socket file.
"""

from __future__ import annotations

import subprocess
import sys

from easydel.workers._ipc_utils import (
    build_cpu_worker_env,
    default_ipc_dir,
    make_ipc_endpoint,
    terminate_process,
    unlink_ipc_file,
    wait_for_endpoint,
)
from easydel.workers.loggers import get_logger

from .zmq_client import ResponseStoreWorkerClient

logger = get_logger(__name__)

_WORKER_MAIN_MODULE = "easydel.workers.response_store.worker_main"


class ResponseStoreWorkerManager:
    """Spawns and manages a response store worker process and ZMQ client.

    When an explicit endpoint is supplied to ``start()``, the manager
    connects to an existing worker. Otherwise it spawns a new worker
    subprocess and manages its lifecycle (startup, health check,
    shutdown, IPC cleanup).

    Attributes:
        endpoint: The ZMQ endpoint of the running worker, or ``None``.
        client: The connected ``ResponseStoreWorkerClient``, or ``None``.
    """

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
        """Initialize the worker manager.

        Args:
            storage_dir: Directory for persistent file storage.
            max_stored_responses: Maximum response records to retain.
            max_stored_conversations: Maximum conversation records to retain.
            compression_level: zlib compression level (0-9).
            startup_timeout: Seconds to wait for the worker to bind.
            ipc_dir: Directory for IPC socket files.
        """
        self._storage_dir = storage_dir
        self._max_stored_responses = max_stored_responses
        self._max_stored_conversations = max_stored_conversations
        self._compression_level = compression_level
        self._startup_timeout = startup_timeout
        self._ipc_dir = ipc_dir or default_ipc_dir(probe_prefix="responses")

        self._client: ResponseStoreWorkerClient | None = None
        self._process: subprocess.Popen | None = None
        self._owned = False
        self._endpoint: str | None = None

    @property
    def endpoint(self) -> str | None:
        """Return the ZMQ endpoint of the running worker.

        Returns:
            str | None: The endpoint URI (e.g. ``"ipc:///tmp/...sock"``)
            once :meth:`start` has succeeded; ``None`` otherwise.
        """
        return self._endpoint

    @property
    def client(self) -> ResponseStoreWorkerClient | None:
        """Return the connected client, if any.

        Returns:
            ResponseStoreWorkerClient | None: The client returned by
            :meth:`start`; ``None`` before start or after shutdown.
        """
        return self._client

    def start(self, *, endpoint: str | None = None) -> ResponseStoreWorkerClient:
        """Start or connect to a response store worker.

        Args:
            endpoint: Optional existing ZMQ endpoint to connect to.
                When ``None``, a new worker subprocess is spawned.

        Returns:
            A connected ``ResponseStoreWorkerClient``.

        Raises:
            RuntimeError: If the worker has already been started.
            TimeoutError: If the spawned worker does not bind within the timeout.
        """
        if self._client:
            raise RuntimeError("Response store worker has already started.")

        needs_spawn = endpoint is None
        if needs_spawn:
            endpoint = self._make_ipc_endpoint("responses")
            self._process = self._spawn_worker(endpoint)
            try:
                self._wait_for_endpoint(endpoint, self._process)
            except Exception:
                self._terminate_process()
                self._cleanup_ipc_file(endpoint)
                raise

        self._owned = needs_spawn
        self._endpoint = endpoint
        self._client = ResponseStoreWorkerClient(endpoint)
        return self._client

    def shutdown(self) -> None:
        """Shut down the worker and release all resources.

        If the worker was spawned by this manager, it sends a shutdown
        command and terminates the process. IPC socket files are cleaned up.
        """
        if self._client is None:
            return

        try:
            if self._owned:
                self._client.shutdown()
            else:
                self._client.close()
        except Exception:
            pass
        finally:
            self._client = None

        self._terminate_process()
        if self._owned:
            self._cleanup_ipc_file(self._endpoint)
        self._endpoint = None
        self._owned = False

    def _spawn_worker(self, endpoint: str) -> subprocess.Popen:
        """Spawn a fresh ``worker_main.py`` subprocess.

        Args:
            endpoint: ZMQ endpoint the worker should bind to.

        Returns:
            subprocess.Popen: Handle to the spawned process. The caller is
            responsible for waiting on bind via :meth:`_wait_for_endpoint`.
        """
        # Run as a module (not as a script path) so the package-relative imports inside
        # ``worker_main`` resolve; a script launch has no parent package.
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

        env = build_cpu_worker_env()

        logger.info(f"Spawning response store worker: {' '.join(cmd)}")
        return subprocess.Popen(cmd, env=env)

    def _wait_for_endpoint(self, endpoint: str, process: subprocess.Popen | None) -> None:
        """Block until the worker binds to ``endpoint`` or the timeout fires.

        For ``ipc://`` endpoints the manager polls for the existence of the
        socket file. The worker process is also monitored so an early exit
        produces a meaningful error rather than a timeout.

        Args:
            endpoint: ZMQ endpoint to monitor.
            process: The spawned worker process; ``None`` skips the
                process-aliveness check.

        Raises:
            RuntimeError: If the worker exits before binding.
            TimeoutError: If the worker has not bound by the deadline.
        """
        wait_for_endpoint(
            endpoint,
            process,
            timeout=self._startup_timeout,
            worker_name="response store",
            log=logger,
        )

    def _make_ipc_endpoint(self, prefix: str) -> str:
        """Build a unique ``ipc://`` endpoint path inside ``_ipc_dir``.

        Args:
            prefix: Tag used in the socket filename for easy identification.

        Returns:
            str: A new ``ipc://`` endpoint URI guaranteed to be unique
            within the IPC directory.
        """
        return make_ipc_endpoint(self._ipc_dir, prefix)

    def _terminate_process(self) -> None:
        """Terminate and reap the worker subprocess if it is still alive.

        First sends ``SIGTERM`` and waits up to 5 seconds; falls back to
        ``SIGKILL`` if the process refuses to exit, always reaping the child.
        """
        process = self._process
        if process is None:
            return
        try:
            terminate_process(process, worker_name="response store", log=logger)
        finally:
            self._process = None

    def _cleanup_ipc_file(self, endpoint: str | None) -> None:
        """Remove the IPC socket file backing an ``ipc://`` endpoint.

        Args:
            endpoint: The endpoint URI to clean up. No-op for non-``ipc://``
                endpoints or when ``None``. Missing files are tolerated.
        """
        unlink_ipc_file(endpoint, log=logger)
