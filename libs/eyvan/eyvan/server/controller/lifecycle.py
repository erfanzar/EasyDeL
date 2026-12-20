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

from eyvan import records as rec
from eyvan._internal.observability import EyvanMetrics
from eyvan.artifacts.secret_capability import SecretCapabilitySigner
from eyvan.artifacts.transfers import ManagedArtifactAccess
from eyvan.artifacts.workload_capability import WorkloadCapabilitySigner
from eyvan.capacity.audit import CapacityLifecycleLogger
from eyvan.config import EyvanSettings
from eyvan.identity.mtls import MutualTlsConfigurationError
from eyvan.server.controller import _support as _sup
from eyvan.server.controller.log_archival import _LogChunkProgress
from eyvan.server.persistence.base import Repository, RepositorySession
from eyvan.server.service.control_plane import ControlPlaneService
from eyvan.server.service.stage import CellStageExecutor
from eyvan.server.service.state import ACTIVE_LEASE_STATES
from eyvan.storage._region_guard import BucketLocation
from eyvan.worker.agent.client import CellAgentClient
from eyvan.worker.agent.models import MutationModel, WorkloadMutationRequest
from eyvan.worker.runtime.node_health import HostReplacementBudget, host_replacement_budget_from_settings

_AGENT_CLIENT_CACHE_SIZE = 128
_K = tp.TypeVar("_K")
_V = tp.TypeVar("_V")
_R = tp.TypeVar("_R")


def _weak_get(table: weakref.WeakValueDictionary[_K, _V], key: _K, factory: tp.Callable[[], _V]) -> _V:
    if (value := table.get(key)) is None:
        value = factory()
        table[key] = value
    return value


class _ControllerLifecycle:
    """Construction, shutdown, cycle-scoped reads, and locks for EyvanController."""

    def __init__(
        self,
        repository: Repository,
        service: ControlPlaneService,
        *,
        settings: EyvanSettings | None = None,
        leader: _sup.LeaderElector | None = None,
        agent_factory: tp.Callable[[rec.CellRecord], CellAgentClient] | None = None,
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
        self.leader = leader or _sup.SingleProcessLeader()
        self.worker_id = f"{socket.gethostname()}:{uuid.uuid4().hex[:12]}"
        self._principal = _sup._system_principal()
        self._agent_clients: OrderedDict[str, CellAgentClient] = OrderedDict()
        self._live_agent_clients: weakref.WeakValueDictionary[str, CellAgentClient] = weakref.WeakValueDictionary()
        self._agent_clients_lock = threading.Lock()
        self._io_executor_lock = threading.Lock()
        self._io_executor: ThreadPoolExecutor | None = None
        self._cycle_cache: _sup._LeaderCycleCache | None = None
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
        self._fleet_capacity_gates: weakref.WeakValueDictionary[str, _sup._FleetCapacityGate] = (
            weakref.WeakValueDictionary()
        )
        self._cell_capacity_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self.metrics = metrics
        self.artifact_access = artifact_access
        self.workload_capability = workload_capability
        self.secret_capability = secret_capability
        self._stage_executor = stage_executor
        self._host_replacement_budget = host_replacement_budget or host_replacement_budget_from_settings(self.settings)
        self._agent_backoff = _sup._UnreachableAgentBackoff(
            base_s=self.settings.cell_reconcile_interval_s, max_s=self.settings.cell_agent_backoff_max_s
        )
        self._stale_build_breaker = _sup._StaleBuildRecycleBreaker()
        self._capacity_lifecycle = CapacityLifecycleLogger(_sup.logger, sink_path=capacity_audit_sink)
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
        return (
            self.repository.snapshot() if hasattr(type(self.repository), "snapshot") else self.repository.transaction()
        )

    def _repo_revision(self) -> int | None:
        rev = getattr(self.repository, "committed_revision", None)
        return rev if isinstance(rev, int) else None

    def _forget_cell_ephemeral_hints(self, cell_id: str) -> None:
        self._cell_head_ips.pop(cell_id, None)
        self._cell_interruption_notices.pop(cell_id, None)
        self._agent_observed_cells.discard(cell_id)
        for key in [k for k in self._cell_ingress_ports_synced if k[0] == cell_id]:
            self._cell_ingress_ports_synced.pop(key, None)
        if callable(clr_ip := getattr(self.service, "clear_cell_head_ip", None)):
            clr_ip(cell_id)

    def _retain_cell_ephemeral_hints(self, live_cell_ids: set[str]) -> None:
        for mapping in (self._cell_head_ips, self._cell_interruption_notices):
            for stale in [cid for cid in mapping if cid not in live_cell_ids]:
                mapping.pop(stale, None)
        self._agent_observed_cells.intersection_update(live_cell_ids)
        for key in [k for k in self._cell_ingress_ports_synced if k[0] not in live_cell_ids]:
            self._cell_ingress_ports_synced.pop(key, None)

    def _invalidate_cycle_cache(self, *keys: str) -> None:
        if self._cycle_cache is not None:
            norm = {"workloads" if k in {"live_workloads", "pending_workloads"} else k for k in keys}
            self._cycle_cache.invalidate(*norm)

    async def _cycle_list(self, key: str, loader: tp.Callable[[RepositorySession], tp.Awaitable[list[_R]]]) -> list[_R]:
        cache = self._cycle_cache
        revision = self._repo_revision() if cache is not None else None
        if cache is not None:
            hit, value = cache.get(key, revision)
            if hit:
                return tp.cast(list[_R], value)
        async with self._read_session() as tx:
            loaded = list(await loader(tx))
        # A concurrent admission may have created the first pool while the
        # snapshot was open. Never tag the old list with the newer revision.
        if cache is not None and revision == self._repo_revision():
            cache.set(key, loaded, revision)
        return loaded

    async def _cached_non_deleted_cells(self) -> list[rec.CellRecord]:
        return await self._cycle_list("cells", lambda tx: tx.list_cells(states=_sup._NON_DELETED_CELL_STATES))

    async def _cached_active_leases(self) -> list[rec.LeaseRecord]:
        return await self._cycle_list("leases", lambda tx: tx.list_leases(states=ACTIVE_LEASE_STATES))

    async def _cached_non_terminal_workloads(self) -> list[rec.WorkloadRecord]:
        return await self._cycle_list(
            "workloads", lambda tx: tx.list_workloads(states=_sup._NON_TERMINAL_WORKLOAD_STATES)
        )

    async def _cached_live_workloads(self) -> list[rec.WorkloadRecord]:
        if self._cycle_cache is None:
            async with self._read_session() as tx:
                return list(await tx.list_workloads(states=_sup._LIVE_WORKLOAD_STATES))
        return [w for w in await self._cached_non_terminal_workloads() if w.state in _sup._LIVE_WORKLOAD_STATES]

    async def _cached_pending_workloads(self) -> list[rec.WorkloadRecord]:
        if self._cycle_cache is None:
            async with self._read_session() as tx:
                return list(await tx.list_workloads(state=rec.WorkloadState.PENDING))
        return [w for w in await self._cached_non_terminal_workloads() if w.state is rec.WorkloadState.PENDING]

    async def _cached_capacity_pools(self) -> list[rec.CapacityPoolRecord]:
        return await self._cycle_list("capacity_pools", lambda tx: tx.list_capacity_pools())

    async def _cached_inference_deployments(self) -> list[rec.InferenceDeploymentRecord]:
        return await self._cycle_list("inference_deployments", lambda tx: tx.list_inference_deployments())

    async def _cached_expansion_admissions(self) -> list[rec.ExpansionAdmissionRecord]:
        return await self._cycle_list(
            "expansion_admissions", lambda tx: tx.list_expansion_admissions(state=rec.ExpansionAdmissionState.ADMITTING)
        )

    def _blocking_executor(self) -> ThreadPoolExecutor:
        with self._io_executor_lock:
            if self._io_executor is None:
                workers = max(
                    32, self.settings.cell_reconcile_concurrency * 2, self.settings.outbox_dispatch_concurrency * 2
                )
                self._io_executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="eyvan-ctrl-io")
            return self._io_executor

    async def _run_blocking(self, fn: tp.Callable[..., _R], *args: tp.Any, **kwargs: tp.Any) -> _R:
        call = functools.partial(fn, *args, **kwargs) if kwargs else functools.partial(fn, *args)
        return await asyncio.get_running_loop().run_in_executor(self._blocking_executor(), call)

    def _measure_reconcile(self, operation: str) -> tp.ContextManager[None]:
        return contextlib.nullcontext() if self.metrics is None else self.metrics.measure_reconcile(operation)

    async def _drain_settlements(self, *, timeout_s: float) -> None:
        await _sup.drain_tasks(self._settling_workloads.values(), timeout_s=timeout_s)

    def _log_archive_lock(self, workload_id: str, attempt: int) -> asyncio.Lock:
        return _weak_get(self._log_archive_locks, (workload_id, attempt), asyncio.Lock)

    async def _best_effort_archive_logs(self, workload: rec.WorkloadRecord, *, locked: bool = False) -> None:
        try:
            if locked:
                async with self._log_archive_lock(workload.id, workload.attempt):
                    await self._archive_terminal_logs(workload)
            else:
                await self._archive_terminal_logs(workload)
        except Exception:
            _sup.logger.warning("could not archive logs for %s before release", workload.id, exc_info=True)

    async def _drain_background_phases(self, *, timeout_s: float) -> None:
        pending = list(self._background_phases.values())
        self._background_phases.clear()
        await _sup.drain_tasks(pending, timeout_s=timeout_s)

    async def close(self) -> None:
        drain_s = max(self.settings.cell_reconcile_interval_s, 1.0)
        await self._drain_background_phases(timeout_s=drain_s)
        await self._drain_settlements(timeout_s=drain_s)
        await _sup.drain_tasks(self._observing_cells.values(), timeout_s=drain_s)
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

    def _default_agent(self, cell: rec.CellRecord) -> CellAgentClient:
        if not cell.endpoint:
            raise RuntimeError(f"cell {cell.id!r} has no cell-agent endpoint")
        key = f"{cell.endpoint}\0{self.settings.agent_shared_secret or ''}"
        with self._agent_clients_lock:
            if (client := self._live_agent_clients.get(key)) is None:
                mtls = None
                if self.settings.mutual_tls_client_enabled:
                    mtls = self.settings.mutual_tls_files()
                    if not mtls.has_trust_anchor or not mtls.has_identity:
                        raise MutualTlsConfigurationError(
                            "an enabled mutual TLS client requires a trust bundle, certificate and private key"
                        )
                client = (
                    CellAgentClient(cell.endpoint, token=self.settings.agent_shared_secret, mtls=mtls)
                    if mtls is not None
                    else CellAgentClient(cell.endpoint, token=self.settings.agent_shared_secret)
                )
                weakref.finalize(client, client.client.close)
                self._live_agent_clients[key] = client
            self._agent_clients[key] = client
            self._agent_clients.move_to_end(key)
            if len(self._agent_clients) > _AGENT_CLIENT_CACHE_SIZE:
                self._agent_clients.popitem(last=False)
            return client

    def _fleet_capacity_gate(self, fleet_name: str) -> _sup._FleetCapacityGate:
        return _weak_get(self._fleet_capacity_gates, fleet_name, _sup._FleetCapacityGate)

    def _cell_capacity_lock(self, cell_id: str) -> asyncio.Lock:
        return _weak_get(self._cell_capacity_locks, cell_id, asyncio.Lock)

    async def _fleet_name_for_cell(self, cell: rec.CellRecord) -> str | None:
        if cell.pool_id is None:
            return None
        if self._cycle_cache is not None:
            return next((p.fleet_name for p in await self._cached_capacity_pools() if p.id == cell.pool_id), None)
        async with self._read_session() as tx:
            pool = await tx.get_capacity_pool(cell.pool_id)
        return None if pool is None else pool.fleet_name

    @asynccontextmanager
    async def _capacity_operation(self, cell: rec.CellRecord) -> tp.AsyncIterator[None]:
        fleet_name = await self._fleet_name_for_cell(cell)
        cell_lock = self._cell_capacity_lock(cell.id)
        if fleet_name is None:
            async with cell_lock:
                yield
            return
        async with self._fleet_capacity_gate(fleet_name).operation(), cell_lock:
            yield

    @staticmethod
    def _mutation(command: rec.OutboxRecord, fencing_token: str) -> MutationModel:
        return MutationModel(
            idempotency_key=command.idempotency_key,
            generation=command.generation,
            fencing_token=fencing_token,
            correlation_id=command.correlation_id,
        )

    @staticmethod
    def _lease_mutation(
        command: rec.OutboxRecord, *, lease_id: str, generation: int, fencing_token: str, suffix: str = ""
    ) -> MutationModel:
        return MutationModel(
            idempotency_key=f"{command.idempotency_key}:{lease_id}{f':{suffix}' if suffix else ''}",
            generation=generation,
            fencing_token=fencing_token,
            correlation_id=command.correlation_id,
        )

    @classmethod
    def _lease_mutation_req(
        cls, command: rec.OutboxRecord, *, lease_id: str, generation: int, fencing_token: str, suffix: str = ""
    ) -> WorkloadMutationRequest:
        return WorkloadMutationRequest(
            mutation=cls._lease_mutation(
                command, lease_id=lease_id, generation=generation, fencing_token=fencing_token, suffix=suffix
            )
        )

    async def _load_cell(self, command: rec.OutboxRecord) -> rec.CellRecord:
        async with self.repository.transaction() as tx:
            cell = await tx.get_cell(command.aggregate_id)
        if cell is None:
            raise _sup.StaleOutboxCommand(f"cell {command.aggregate_id!r} no longer exists")
        if cell.generation != command.generation:
            raise _sup.StaleOutboxCommand(
                f"cell {cell.id!r} is generation {cell.generation}, command is {command.generation}"
            )
        return cell

    @staticmethod
    def _required_agent_endpoint(cell: rec.CellRecord) -> str:
        if cell.endpoint is None:
            raise RuntimeError("native workload gang cells require a trusted cell-agent endpoint")
        return cell.endpoint
