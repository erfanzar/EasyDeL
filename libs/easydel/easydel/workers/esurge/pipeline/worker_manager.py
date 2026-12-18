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

"""Lifecycle for the tokenizer subprocess and native in-process detokenizer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from surgecore import Detokenizer

from easydel.utils import flags
from easydel.workers._zmq_rpc import ZmqWorkerSupervisor, cleanup_supervised_worker, supervisor_attr
from easydel.workers.loggers import get_logger

from .zmq_workers import TokenizerWorkerClient

logger = get_logger(__name__)
DEFAULT_WORKER_STARTUP_TIMEOUT = float(
    next(spec.default for spec in flags.registered_flags() if spec.name == flags.EASYDEL_WORKER_STARTUP_TIMEOUT)
)


def _cleanup_owned_worker(process: subprocess.Popen | None, endpoint: str | None) -> None:
    cleanup_supervised_worker(process, endpoint, "tokenizer")


class WorkerManager:
    """Own one tokenizer ZMQ worker and one native batched :class:`surgecore.Detokenizer`."""

    _startup_timeout = supervisor_attr("startup_timeout")
    _ipc_dir = supervisor_attr("ipc_dir")
    _tokenizer_client = supervisor_attr("client")
    _tokenizer_process = supervisor_attr("process")
    _tokenizer_owned = supervisor_attr("owned")
    _tokenizer_endpoint = supervisor_attr("endpoint")
    _process_finalizer = supervisor_attr("finalizer")

    def __init__(
        self,
        tokenizer_source: str | None,
        *,
        tokenizer_kwargs: dict[str, Any] | None = None,
        startup_timeout: float | None = None,
        ipc_dir: str | None = None,
    ) -> None:
        """Store tokenizer loading and subprocess lifecycle configuration."""
        self._tokenizer_source = tokenizer_source
        self._tokenizer_kwargs = tokenizer_kwargs or {}
        self._supervisor: ZmqWorkerSupervisor[TokenizerWorkerClient] = ZmqWorkerSupervisor(
            worker_name="tokenizer",
            ipc_prefix="tokenizer",
            startup_timeout=self._resolve_startup_timeout(startup_timeout),
            ipc_dir=ipc_dir,
            timeout_hint="Increase `worker_startup_timeout` or set `EASYDEL_WORKER_STARTUP_TIMEOUT`.",
            use_finalizer=True,
            log=logger,
        )
        self._detokenizer_client: Detokenizer | None = None

    @property
    def tokenizer_endpoint(self) -> str | None:
        """The owned or attached tokenizer endpoint, or ``None`` before startup."""
        return self._supervisor.endpoint

    @property
    def is_running(self) -> bool:
        """Whether tokenizer/detokenizer clients or an owned tokenizer subprocess are active."""
        return self._detokenizer_client is not None or self._supervisor.is_running

    def start(
        self, *, detokenizer_max_states: int, tokenizer_endpoint: str | None
    ) -> tuple[TokenizerWorkerClient, Detokenizer]:
        """Start the tokenizer client and construct the native detokenizer."""
        if self.is_running:
            raise RuntimeError("WorkerManager has already started clients.")
        if not self._tokenizer_source:
            raise ValueError("Tokenizer identifier must be provided.")
        tok_client = self._supervisor.start(
            endpoint=tokenizer_endpoint,
            spawn_fn=self._spawn_worker,
            client_factory=TokenizerWorkerClient,
            wait_fn=lambda ep, proc: self._wait_for_endpoint("tokenizer", ep, proc),
            owner=self,
            already_started_msg="WorkerManager has already started clients.",
        )
        try:
            kwargs = dict(self._tokenizer_kwargs)
            kwargs.setdefault("trust_remote_code", flags.get_bool(flags.ESURGE_WORKER_TRUST_REMOTE_CODE))
            from easydel.utils.tokenizer_utils import load_tokenizer

            self._detokenizer_client = Detokenizer(
                load_tokenizer(self._tokenizer_source, **kwargs),
                context_window=max(0, flags.get_int(flags.ESURGE_DETOKENIZER_CONTEXT_WINDOW)),
                max_states=detokenizer_max_states,
            )
        except BaseException:
            self._supervisor.shutdown(graceful=False)
            raise
        return tok_client, self._detokenizer_client

    def shutdown(self) -> None:
        """Release native decode state and reliably stop and reap an owned tokenizer worker."""
        try:
            if self._detokenizer_client is not None:
                try:
                    self._detokenizer_client.shutdown()
                except Exception:
                    logger.debug("Detokenizer shutdown encountered an error", exc_info=True)
                finally:
                    self._detokenizer_client = None
        finally:
            self._supervisor.shutdown(grace_timeout=1.0)

    def drain_workers(self) -> None:
        """Flush native detokenization state and acknowledge the stateless tokenizer worker."""
        for name, client in (("tokenizer", self._supervisor.client), ("detokenizer", self._detokenizer_client)):
            if client is not None:
                try:
                    client.drain()
                except Exception as exc:
                    logger.warning("Failed to drain %s worker: %s", name, exc)

    def _resolve_startup_timeout(self, startup_timeout: float | None) -> float:
        if startup_timeout is not None:
            if (timeout := float(startup_timeout)) <= 0:
                raise ValueError("startup_timeout must be greater than 0.")
            return timeout
        if (timeout := flags.get_float(flags.EASYDEL_WORKER_STARTUP_TIMEOUT)) <= 0:
            logger.warning(
                "Ignoring invalid %s=%r; expected a positive timeout in seconds.",
                flags.EASYDEL_WORKER_STARTUP_TIMEOUT,
                timeout,
            )
            return DEFAULT_WORKER_STARTUP_TIMEOUT
        return timeout

    def _spawn_worker(self, endpoint: str) -> subprocess.Popen:
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("worker_main.py")),
            "tokenizer",
            "--endpoint",
            endpoint,
            "--tokenizer-path",
            str(self._tokenizer_source),
            "--tokenizer-kwargs",
            json.dumps(self._tokenizer_kwargs),
            "--parent-pid",
            str(os.getpid()),
        ]
        return self._supervisor.spawn(cmd)

    def _wait_for_endpoint(self, worker_name: str, endpoint: str, process: subprocess.Popen | None) -> None:
        self._supervisor.wait_ready(endpoint, process, worker_name=worker_name, clock=time.time, sleep=time.sleep)
