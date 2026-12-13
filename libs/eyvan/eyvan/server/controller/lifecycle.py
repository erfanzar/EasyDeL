# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Construction, shutdown, cycle-scoped read helpers, and concurrency gates."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import socket
import threading
import typing as tp
import uuid
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime

from eyvan._internal.observability import EyvanMetrics
from eyvan.artifacts.secret_capability import SecretCapabilitySigner
from eyvan.artifacts.transfers import ManagedArtifactAccess
from eyvan.artifacts.workload_capability import WorkloadCapabilitySigner
from eyvan.capacity.audit import CapacityLifecycleLogger
from eyvan.config import EyvanSettings
from eyvan.identity.mtls import MutualTlsConfigurationError
from eyvan.records import (
    CapacityPoolRecord,
    CellRecord,
    ExpansionAdmissionRecord,
    ExpansionAdmissionState,
    InferenceDeploymentRecord,
    LeaseRecord,
    OutboxRecord,
    WorkloadRecord,
    WorkloadState,
)
from eyvan.server.controller._support import (
    _LIVE_WORKLOAD_STATES,
    _NON_DELETED_CELL_STATES,
    LeaderElector,
    SingleProcessLeader,
    StaleOutboxCommand,
    _FleetCapacityGate,
    _LeaderCycleCache,
    _StaleBuildRecycleBreaker,
    _system_principal,
    _UnreachableAgentBackoff,
    drain_tasks,
)
from eyvan.server.controller._support import (
    logger as _controller_logger,
)
from eyvan.server.controller.log_archival import _LogChunkProgress
from eyvan.server.persistence.base import Repository, RepositorySession
from eyvan.server.service.control_plane import ControlPlaneService
from eyvan.server.service.stage import CellStageExecutor
from eyvan.server.service.state import ACTIVE_LEASE_STATES
from eyvan.storage._region_guard import BucketLocation
from eyvan.worker.agent.client import CellAgentClient
from eyvan.worker.agent.models import MutationModel
from eyvan.worker.runtime.node_health import HostReplacementBudget, host_replacement_budget_from_settings

_AGENT_CLIENT_CACHE_SIZE = 128

_R = tp.TypeVar("_R")


class _ControllerLifecycle:
    """Construction, shutdown, cycle-scoped reads, and locks for EyvanController."""

    def __init__(
        self,
        repository: Repository,
        service: ControlPlaneService,
        *,
        settings: EyvanSettings | None = None,
        leader: LeaderElector | None = None,
        agent_factory: tp.Callable[[CellRecord], CellAgentClient] | None = None,
        metrics: EyvanMetrics | None = None,
        artifact_access: ManagedArtifactAccess | None = None,
        workload_capability: WorkloadCapabilitySigner | None = None,
        secret_capability: SecretCapabilitySigner | None = None,
        stage_executor: CellStageExecutor | None = None,
        host_replacement_budget: HostReplacementBudget | None = None,
        capacity_audit_sink: str | None = None,
        location_resolver: tp.Callable[[str], BucketLocation | None] | None = None,
        inference_scraper: tp.Any | None = None,
        on_inference_replica_draining: tp.Callable[[str, str], None] | None = None,
    ):
        self.repository = repository
        self.service = service
        self.settings = settings or EyvanSettings.from_env()
        self.leader = leader or SingleProcessLeader()
        self.worker_id = f"{socket.gethostname()}:{uuid.uuid4().hex[:12]}"
        self._principal = _system_principal()
        self._agent_clients: OrderedDict[str, CellAgentClient] = OrderedDict()
        self._live_agent_clients: weakref.WeakValueDictionary[str, CellAgentClient] = weakref.WeakValueDictionary()
        self._agent_clients_lock = threading.Lock()
        self._io_executor: ThreadPoolExecutor | None = None
        self._io_executor_lock = threading.Lock()
        self._cycle_cache: _LeaderCycleCache | None = None
        self._indeterminate_since: dict[tuple[str, int], datetime] = {}
        self._log_chunk_progress: dict[tuple[str, int], _LogChunkProgress] = {}
        self._settling_workloads: dict[tuple[str, int], asyncio.Task[None]] = {}
        self._observing_cells: dict[tuple[str, int], asyncio.Task[bool]] = {}
        self._background_phases: dict[str, asyncio.Task[bool]] = {}
        self._log_archive_locks: weakref.WeakValueDictionary[tuple[str, int], asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._owns_agent_clients = agent_factory is None
        self._agent_factory = agent_factory or self._default_agent
        self._leader_cycle_lock = asyncio.Lock()
        self._fleet_capacity_gates: weakref.WeakValueDictionary[str, _FleetCapacityGate] = weakref.WeakValueDictionary()
        self._cell_capacity_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self.metrics = metrics
        self.artifact_access = artifact_access
        self.workload_capability = workload_capability
        self.secret_capability = secret_capability
        self._stage_executor = stage_executor
        self._host_replacement_budget = host_replacement_budget or host_replacement_budget_from_settings(self.settings)
        self._agent_backoff = _UnreachableAgentBackoff(
            base_s=self.settings.cell_reconcile_interval_s,
            max_s=self.settings.cell_agent_backoff_max_s,
        )
        self._stale_build_breaker = _StaleBuildRecycleBreaker()
        self._capacity_lifecycle = CapacityLifecycleLogger(_controller_logger, sink_path=capacity_audit_sink)
        self.location_resolver = location_resolver
        self._inference_scraper = inference_scraper
        self._on_inference_replica_draining = on_inference_replica_draining
        self._acquisition_backoff_announcements: dict[str, str | None] = {}
        self._cell_interruption_notices: dict[str, dict[str, tp.Any]] = {}
        self._cell_head_ips: dict[str, str] = {}
        self._agent_observed_cells: set[str] = set()
        self._cell_ingress_ports_synced: dict[tuple[str, tuple[int, ...]], float] = {}
        self._replica_probe_error_logged: dict[str, tuple[str, float]] = {}

    def _read_session(self):
        """Return a lock-free committed snapshot when the store defines one."""

        if hasattr(type(self.repository), "snapshot"):
            return self.repository.snapshot()
        return self.repository.transaction()

    def _repo_revision(self) -> int | None:
        revision = getattr(self.repository, "committed_revision", None)
        return revision if isinstance(revision, int) else None

    def _invalidate_cycle_cache(self, *keys: str) -> None:
        cache = self._cycle_cache
        if cache is not None:
            cache.invalidate(*keys)

    async def _cycle_list(
        self,
        key: str,
        loader: tp.Callable[[RepositorySession], tp.Awaitable[list[_R]]],
    ) -> list[_R]:
        """Load a list once per leader cycle unless invalidated by a write."""

        cache = self._cycle_cache
        if cache is not None:
            rev = self._repo_revision()
            hit, value = cache.get(key, rev)
            if hit:
                return tp.cast(list[_R], value)
        async with self._read_session() as tx:
            loaded = list(await loader(tx))
        if cache is not None:
            cache.set(key, loaded, self._repo_revision())
        return loaded

    async def _cached_non_deleted_cells(self) -> list[CellRecord]:
        return await self._cycle_list("cells", lambda tx: tx.list_cells(states=_NON_DELETED_CELL_STATES))

    async def _cached_active_leases(self) -> list[LeaseRecord]:
        return await self._cycle_list("leases", lambda tx: tx.list_leases(states=ACTIVE_LEASE_STATES))

    async def _cached_live_workloads(self) -> list[WorkloadRecord]:
        return await self._cycle_list("live_workloads", lambda tx: tx.list_workloads(states=_LIVE_WORKLOAD_STATES))

    async def _cached_pending_workloads(self) -> list[WorkloadRecord]:
        return await self._cycle_list("pending_workloads", lambda tx: tx.list_workloads(state=WorkloadState.PENDING))

    async def _cached_capacity_pools(self) -> list[CapacityPoolRecord]:
        return await self._cycle_list("capacity_pools", lambda tx: tx.list_capacity_pools())

    async def _cached_inference_deployments(self) -> list[InferenceDeploymentRecord]:
        return await self._cycle_list("inference_deployments", lambda tx: tx.list_inference_deployments())

    async def _cached_expansion_admissions(self) -> list[ExpansionAdmissionRecord]:
        return await self._cycle_list(
            "expansion_admissions",
            lambda tx: tx.list_expansion_admissions(state=ExpansionAdmissionState.ADMITTING),
        )

    def _blocking_executor(self) -> ThreadPoolExecutor:
        with self._io_executor_lock:
            if self._io_executor is None:
                workers = max(
                    32,
                    self.settings.cell_reconcile_concurrency * 2,
                    self.settings.outbox_dispatch_concurrency * 2,
                )
                self._io_executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="eyvan-ctrl-io")
            return self._io_executor

    async def _run_blocking(self, fn: tp.Callable[..., _R], *args: tp.Any, **kwargs: tp.Any) -> _R:
        """Run a synchronous agent/provider call on the bounded controller I/O pool."""

        loop = asyncio.get_running_loop()
        call = functools.partial(fn, *args, **kwargs) if kwargs else functools.partial(fn, *args)
        return await loop.run_in_executor(self._blocking_executor(), call)

    def _measure_reconcile(self, operation: str) -> tp.ContextManager[None]:
        if self.metrics is None:
            return contextlib.nullcontext()
        return self.metrics.measure_reconcile(operation)

    async def _drain_settlements(self, *, timeout_s: float) -> None:
        await drain_tasks(self._settling_workloads.values(), timeout_s=timeout_s)

    def _log_archive_lock(self, workload_id: str, attempt: int) -> asyncio.Lock:
        key = (workload_id, attempt)
        lock = self._log_archive_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._log_archive_locks[key] = lock
        return lock

    async def _drain_background_phases(self, *, timeout_s: float) -> None:
        pending = list(self._background_phases.values())
        self._background_phases.clear()
        await drain_tasks(pending, timeout_s=timeout_s)

    async def close(self) -> None:
        """Release cached HTTP pools, bounded I/O threads, and scheduler leadership."""

        drain_s = max(self.settings.cell_reconcile_interval_s, 1.0)
        await self._drain_background_phases(timeout_s=drain_s)
        await self._drain_settlements(timeout_s=drain_s)
        await drain_tasks(self._observing_cells.values(), timeout_s=drain_s)
        if self._owns_agent_clients:
            with self._agent_clients_lock:
                clients = list(self._live_agent_clients.values())
                self._agent_clients.clear()
                self._live_agent_clients.clear()
            for client in clients:
                await asyncio.to_thread(client.close)
        with self._io_executor_lock:
            executor = self._io_executor
            self._io_executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        self._cycle_cache = None
        await self.leader.release()

    def _default_agent(self, cell: CellRecord) -> CellAgentClient:
        if not cell.endpoint:
            raise RuntimeError(f"cell {cell.id!r} has no cell-agent endpoint")
        key = f"{cell.endpoint}\0{self.settings.agent_shared_secret or ''}"
        with self._agent_clients_lock:
            client = self._live_agent_clients.get(key)
            if client is None:
                if self.settings.mutual_tls_client_enabled:
                    mtls = self.settings.mutual_tls_files()
                    if not mtls.has_trust_anchor or not mtls.has_identity:
                        raise MutualTlsConfigurationError(
                            "an enabled mutual TLS client requires a trust bundle, certificate and private key"
                        )
                    client = CellAgentClient(cell.endpoint, token=self.settings.agent_shared_secret, mtls=mtls)
                else:
                    client = CellAgentClient(cell.endpoint, token=self.settings.agent_shared_secret)
                weakref.finalize(client, client.client.close)
                self._live_agent_clients[key] = client
            self._agent_clients[key] = client
            self._agent_clients.move_to_end(key)
            if len(self._agent_clients) > _AGENT_CLIENT_CACHE_SIZE:
                self._agent_clients.popitem(last=False)
            return client

    def _fleet_capacity_gate(self, fleet_name: str) -> _FleetCapacityGate:
        gate = self._fleet_capacity_gates.get(fleet_name)
        if gate is None:
            gate = _FleetCapacityGate()
            self._fleet_capacity_gates[fleet_name] = gate
        return gate

    def _cell_capacity_lock(self, cell_id: str) -> asyncio.Lock:
        lock = self._cell_capacity_locks.get(cell_id)
        if lock is None:
            lock = asyncio.Lock()
            self._cell_capacity_locks[cell_id] = lock
        return lock

    async def _fleet_name_for_cell(self, cell: CellRecord) -> str | None:
        if cell.pool_id is None:
            return None
        if self._cycle_cache is not None:
            pools = await self._cached_capacity_pools()
            for pool in pools:
                if pool.id == cell.pool_id:
                    return pool.fleet_name
            return None
        async with self._read_session() as transaction:
            pool = await transaction.get_capacity_pool(cell.pool_id)
        return None if pool is None else pool.fleet_name

    @asynccontextmanager
    async def _capacity_operation(self, cell: CellRecord) -> tp.AsyncIterator[None]:
        fleet_name = await self._fleet_name_for_cell(cell)
        cell_lock = self._cell_capacity_lock(cell.id)
        if fleet_name is None:
            async with cell_lock:
                yield
            return
        async with self._fleet_capacity_gate(fleet_name).operation():
            async with cell_lock:
                yield

    @staticmethod
    def _mutation(command: OutboxRecord, fencing_token: str) -> MutationModel:
        return MutationModel(
            idempotency_key=command.idempotency_key,
            generation=command.generation,
            fencing_token=fencing_token,
            correlation_id=command.correlation_id,
        )

    async def _load_cell(self, command: OutboxRecord) -> CellRecord:
        async with self.repository.transaction() as transaction:
            cell = await transaction.get_cell(command.aggregate_id)
        if cell is None:
            raise StaleOutboxCommand(f"cell {command.aggregate_id!r} no longer exists")
        if cell.generation != command.generation:
            raise StaleOutboxCommand(
                f"cell {cell.id!r} is generation {cell.generation}, command is {command.generation}"
            )
        return cell

    @staticmethod
    def _required_agent_endpoint(cell: CellRecord) -> str:
        endpoint = cell.endpoint
        if endpoint is None:
            raise RuntimeError("native workload gang cells require a trusted cell-agent endpoint")
        return endpoint
