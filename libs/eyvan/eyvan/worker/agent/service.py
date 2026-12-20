# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Cell-agent service composed from independent capacity, state, and execution backends."""

from __future__ import annotations

import logging
import typing as tp
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from fastapi import HTTPException

from eyvan._internal.correlation import traced_operation
from eyvan._internal.json_types import JsonObject, JsonValue, model_json
from eyvan.capacity import DEFINITIVE_CAPACITY_LOSS_STATUSES, READY_CAPACITY_STATUSES, CapacityStatus
from eyvan.capacity.drivers.base import (
    CapacityDriver,
    CellObservation,
    ExecutionDriver,
    ExecutionDriverResolver,
    ExecutionWorkloadObservation,
    ExecutionWorkloadReport,
    ExecutionWorkloadStatus,
    MutationContext,
    StaleMutationError,
    UnsupportedCapabilityError,
    canonical_execution_backend,
    rollback_context,
)
from eyvan.capacity.drivers.registry import DEFAULT_CAPACITY_BACKENDS
from eyvan.capacity.fleet_state import FleetStateStore, StaleFenceError
from eyvan.config import EyvanSettings
from eyvan.identity.mtls import MutualTlsConfigurationError, MutualTlsFiles
from eyvan.worker.agent import models as _m
from eyvan.worker.device_metrics import DeviceSample
from eyvan.worker.device_probe import (
    DEVICE_SCOPES_KEY,
    DeviceProbeRequest,
    matching_samples,
    restrict_device_scopes,
)
from eyvan.worker.runtime import _runtime_common as _rc
from eyvan.worker.runtime.native_remote import NativeRemoteExecutor
from eyvan.worker.runtime.native_slice import MultiHostStageCapableDriver, NativeSliceExecutor
from eyvan.worker.runtime.registry import (
    ExecCapableExecutionDriver,
    IntrospectableExecutionDriver,
    NativeGangCell,
    RankedExecCapableExecutionDriver,
    StructuredLogExecutionDriver,
)
from eyvan.worker.runtime.stage_executor import AssetStageDriver, AssetStageVerdict, LocalAssetStageExecutor

if tp.TYPE_CHECKING:
    from eyvan.worker.runtime.native_gang import NativeGangWorkloadResult

_HOST_LOCAL_EXECUTION_BACKENDS = frozenset(("native-local",))
_REMOTE_STAGING_EXECUTION_BACKENDS = frozenset(("eyvan-native",))
_EXPOSED_PORT_ENV_KEYS = ("EYVAN_INFERENCE_PORT", "EYVAN_INFERENCE_METRICS_PORT", "EYVAN_SERVICE_PORT")
logger = logging.getLogger(__name__)
_D = tp.TypeVar("_D")

CellStageDriver: tp.TypeAlias = AssetStageDriver
MutationRequest: tp.TypeAlias = (
    _m.CapacityRequest | _m.CheckpointRequest | _m.WorkloadMutationRequest | _m.WorkloadRequest
)
GangMemberKey: tp.TypeAlias = tuple[str, str, int, str] | tuple[str, str, int, str, str]


def _exposed_ports_from_workload_spec(spec: tp.Mapping[str, JsonValue]) -> tuple[int, ...]:
    ports: set[int] = set()
    for env_key in ("env", "environment"):
        if not isinstance(raw_env := spec.get(env_key), dict):
            continue
        for key in _EXPOSED_PORT_ENV_KEYS:
            if isinstance(raw_val := raw_env.get(key), bool):
                continue
            parsed = (
                raw_val
                if isinstance(raw_val, int)
                else (int(raw_val.strip()) if isinstance(raw_val, str) and raw_val.strip().isdigit() else 0)
            )
            if 1 <= parsed <= 65535:
                ports.add(parsed)
    return tuple(sorted(ports))


def _extract_workload_id(spec: tp.Mapping[str, JsonValue]) -> str:
    metadata = spec.get("metadata")
    workload_id = metadata.get("eyvan_workload_id") if isinstance(metadata, dict) else None
    if not isinstance(workload_id, str) or not workload_id.strip():
        raise InvalidWorkloadRequestError("workload metadata must include a non-empty eyvan_workload_id")
    return workload_id.strip()


def _rollback_or_reraise(
    exc: BaseException, retire_fn: tp.Callable[[], None] | None, remote_id: str | None, *, label: str, stale: bool
) -> tp.NoReturn:
    if retire_fn is not None and remote_id is not None:
        try:
            retire_fn()
        except BaseException as cleanup_exc:
            if stale:
                msg = f"{exc}; {label} {remote_id!r} could not be retired after lease loss"
                raise StaleMutationError(msg) from cleanup_exc
            msg = f"{exc}; {label} {remote_id!r} could not be retired after {type(exc).__name__}"
            raise RuntimeError(msg) from cleanup_exc
    if stale:
        raise StaleMutationError(str(exc)) from exc
    raise exc


class InvalidWorkloadRequestError(HTTPException, ValueError):  # pyright: ignore[reportUnsafeMultipleInheritance]
    def __init__(self, detail: str) -> None:
        HTTPException.__init__(self, status_code=422, detail=detail)
        ValueError.__init__(self, detail)


class GangExecutionDriver(tp.Protocol):
    def submit(self, spec: tp.Mapping[str, JsonValue]) -> str: ...
    def status(self, remote_id: str) -> NativeGangWorkloadResult: ...
    def stop(self, remote_id: str) -> None: ...
    def checkpoint(self, remote_id: str, *, hook: str, output_uri: str | None, context: MutationContext) -> str: ...
    def retire(self, remote_id: str) -> None: ...
    def logs(self, remote_id: str) -> str: ...
    def close(self) -> None: ...


_context = _rc.mutation_context


def _workload_observation(report: ExecutionWorkloadReport) -> _m.WorkloadObservation:
    if isinstance(report, ExecutionWorkloadObservation):
        return _m.WorkloadObservation(remote_id=report.remote_id, status=report.status, message=report.message)
    return _m.WorkloadObservation(remote_id=report["remote_id"], status=report["status"], message=report["message"])


def _retire_observation(report: ExecutionWorkloadReport) -> _m.WorkloadObservation:
    obs = _workload_observation(report)
    if not isinstance(report, ExecutionWorkloadObservation):
        workers = tp.cast("list[dict[str, tp.Any]]", report.get("workers", []))
        if any(w["status"] not in _rc.QUIESCENT_RETIRE_STATUSES for w in workers):
            upd = {
                "status": ExecutionWorkloadStatus.INDETERMINATE,
                "message": f"retirement not confirmed for every rank; {obs.message}",
            }
            return obs.model_copy(update=upd)
    if obs.status is ExecutionWorkloadStatus.NOT_FOUND:
        return obs.model_copy(
            update={"status": ExecutionWorkloadStatus.STOPPED, "message": "retired; execution record absent"}
        )
    return obs


def _reclaim_obs(remote_id: str, checkpoint_uri: str | None, *, gang: bool = False) -> _m.WorkloadObservation:
    msg = "graceful gang reclaim notice delivered" if gang else "graceful reclaim notice delivered"
    return _m.WorkloadObservation(
        remote_id=remote_id, status=ExecutionWorkloadStatus.CHECKPOINTING, message=msg, checkpoint_uri=checkpoint_uri
    )


def _assert_quiescent(status: ExecutionWorkloadStatus, subject: str) -> None:
    if status not in _rc.QUIESCENT_RETIRE_STATUSES:
        raise RuntimeError(f"{subject} still reports {status} after retirement")


def _attach_checkpoint_uri(
    obs: _m.WorkloadObservation, remote_id: str, executors: tp.Iterable[object]
) -> _m.WorkloadObservation:
    if obs.checkpoint_uri is not None:
        return obs
    for ex in executors:
        if callable(reader := getattr(ex, "read_checkpoint_uri", None)) and isinstance(uri := reader(remote_id), str):
            if uri.strip():
                return obs.model_copy(update={"checkpoint_uri": uri.strip()})
    return obs


class CellAgentService:
    """Reconcile capacity and delegate workloads to a selected execution backend."""

    def __init__(
        self,
        capacity: CapacityDriver | None = None,
        *,
        state: FleetStateStore | None = None,
        executors: ExecutionDriverResolver | None = None,
        settings: EyvanSettings | None = None,
        remote_retire: tp.Callable[[str, str, _m.WorkloadMutationRequest], None] | None = None,
        stager: CellStageDriver | None = None,
    ):
        settings = settings or EyvanSettings.from_env()
        self.settings = settings
        self.state = state or FleetStateStore.from_uri(settings.fleet_state_uri)
        if capacity is None:
            capacity = DEFAULT_CAPACITY_BACKENDS.create(settings.capacity_backend, state=self.state, settings=settings)
        execution_backend = canonical_execution_backend(capacity.capabilities().executor)
        if executors is None:
            from eyvan.worker.runtime.registry import ExecutionDriverResolver as ConfiguredExecutionResolver

            kwargs: dict[str, tp.Any] = {
                "state_dir": settings.agent_state_dir,
                "native_worker_port": settings.native_worker_port,
                "native_worker_token": settings.native_worker_root_secret,
                "gang_initialization": settings.gang_initialization_policy(),
            }
            if settings.mutual_tls_client_enabled and execution_backend == "eyvan-native":
                kwargs["mtls"] = MutualTlsFiles(
                    settings.mutual_tls_trust_bundle, settings.mutual_tls_certificate, settings.mutual_tls_private_key
                )
            executors = ConfiguredExecutionResolver(capacity.capabilities().executor, **kwargs)
        self.capacity = capacity
        self.execution_backend = execution_backend
        self.executors = executors
        self._remote_retire = remote_retire or self._retire_on_source_agent
        if stager is None and self.execution_backend in _HOST_LOCAL_EXECUTION_BACKENDS:
            candidate = LocalAssetStageExecutor.from_environment(Path(settings.agent_state_dir).expanduser() / "stages")
            stager = candidate if candidate.allowed_prefixes else None
        self.stager = stager

    @staticmethod
    def _observation(v: CellObservation) -> _m.AgentObservation:
        return _m.AgentObservation(**{k: getattr(v, k) for k in _m.AgentObservation.model_fields})

    def _with_execution_readiness(self, value: CellObservation) -> CellObservation:
        if value.state not in READY_CAPACITY_STATUSES or not callable(
            probe := getattr(self.executors, "readiness", None)
        ):
            return value
        try:
            ready, detail = probe(value.cell_id, value)
        except Exception as exc:
            return replace(
                value, state=CapacityStatus.EXECUTION_CONNECTING, detail=f"execution readiness probe failed: {exc}"
            )
        return value if ready else replace(value, state=CapacityStatus.EXECUTION_CONNECTING, detail=detail)

    def capabilities(self) -> _m.AgentCapabilities:
        return _m.AgentCapabilities.model_validate(self.capacity.capabilities(), from_attributes=True)

    def inventory(self) -> list[dict[str, str | int | None]]:
        fields = ("name", "desired_state", "generation", "project", "zone", "accelerator_type", "qr_id")
        return [
            {"state": str(r.state), **{k: getattr(r, k) for k in fields}}
            for r in sorted(self.state.load().values(), key=lambda item: item.name)
        ]

    def _traced_capacity(
        self,
        op_name: str,
        request: MutationRequest,
        fn: tp.Callable[[MutationContext], CellObservation],
        *,
        readiness: bool = True,
    ) -> _m.AgentObservation:
        ctx = _context(request)
        with traced_operation(op_name, ctx.correlation_id):
            obs = fn(ctx)
            return self._observation(self._with_execution_readiness(obs) if readiness else obs)

    def observe(self, cell_id: str) -> _m.AgentObservation:
        return self._observation(self._with_execution_readiness(self.capacity.observe(cell_id)))

    def reconcile(self, cell_id: str, request: _m.WorkloadMutationRequest) -> _m.AgentObservation:
        return self._traced_capacity("provider.reconcile", request, lambda c: self.capacity.reconcile(cell_id, c))

    def apply_capacity(self, cell_id: str, request: _m.CapacityRequest) -> _m.AgentObservation:
        return self._traced_capacity(
            "provider.apply_capacity", request, lambda c: self.capacity.apply_capacity(cell_id, request.desired, c)
        )

    def drain(self, cell_id: str, request: _m.WorkloadMutationRequest) -> _m.AgentObservation:
        return self._traced_capacity(
            "provider.drain", request, lambda c: self.capacity.drain(cell_id, c), readiness=False
        )

    def release(self, cell_id: str, request: _m.WorkloadMutationRequest) -> _m.AgentObservation:
        def _release(ctx: MutationContext) -> CellObservation:
            value = self.capacity.release(cell_id, ctx)
            if callable(close_cell := getattr(self.executors, "close_cell", None)):
                close_cell(cell_id)
            return value

        return self._traced_capacity("provider.release", request, _release, readiness=False)

    def ensure_cell_ingress_ports(
        self, cell_id: str, request: _m.CellIngressPortsRequest
    ) -> _m.CellIngressPortsResponse:
        ensure_ports = getattr(self.capacity, "ensure_cell_public_ingress_ports", None)
        return _m.CellIngressPortsResponse(
            cell_id=cell_id,
            ports=tuple(int(p) for p in ensure_ports(cell_id, request.ports)) if callable(ensure_ports) else (),
        )

    def _ensure_exposed_ports_best_effort(self, cell_id: str, spec: tp.Mapping[str, JsonValue]) -> None:
        ports = _exposed_ports_from_workload_spec(spec)
        if not ports or not callable(ensure_ports := getattr(self.capacity, "ensure_cell_public_ingress_ports", None)):
            return
        try:
            ensure_ports(cell_id, ports)
        except Exception as exc:
            logger.warning("best-effort public ingress sync for cell %s ports %s failed: %s", cell_id, ports, exc)

    def worker_builds(self, cell_id: str) -> list[dict[str, object]] | None:
        collect = getattr(self._executor(cell_id), "worker_builds", None)
        return None if collect is None else list(collect())

    def close(self) -> None:
        if callable(close_fn := getattr(self.executors, "close", None)):
            close_fn()

    def _run_fenced_submit(
        self,
        cell_id: str,
        spec: tp.Mapping[str, JsonValue],
        submission_cm: tp.ContextManager[tp.Iterable[JsonObject]],
        retire_pred: tp.Callable[[JsonObject], None],
        clear_preds: tp.Callable[[], None],
        launch: tp.Callable[[], tuple[str, tp.Callable[[bool], None]]],
        *,
        label: str,
        cleanup: tp.Callable[[], None] | None = None,
    ) -> _m.WorkloadObservation:
        launched_id: str | None = None
        rollback: tp.Callable[[bool], None] | None = None
        try:
            with submission_cm as predecessors:
                for predecessor in predecessors:
                    retire_pred(predecessor)
                    self.state.require_lease()
                clear_preds()
                self.state.require_lease()
                launched_id, rollback = launch()
                self.state.require_lease()
        except BaseException as exc:
            stale = isinstance(exc, StaleFenceError)
            retire_fn = (lambda: rollback(stale)) if rollback is not None and launched_id is not None else None
            _rollback_or_reraise(exc, retire_fn, launched_id, label=label, stale=stale)
        finally:
            if cleanup is not None:
                cleanup()
        self._ensure_exposed_ports_best_effort(cell_id, spec)
        assert launched_id is not None
        return _m.WorkloadObservation(remote_id=launched_id, status=ExecutionWorkloadStatus.SUBMITTED)

    def submit(self, cell_id: str, request: _m.WorkloadRequest) -> _m.WorkloadObservation:
        workload_id = _extract_workload_id(request.spec)
        context = _context(request)
        expected = request.spec.get("submission_id")
        if expected is None:
            remote_id = context.idempotency_key
        elif isinstance(expected, str) and expected.strip():
            remote_id = expected.strip()
        else:
            raise InvalidWorkloadRequestError("workload submission_id must be a non-empty string")

        def _launch() -> tuple[str, tp.Callable[[bool], None]]:
            ex = self._executor(cell_id)
            spec = request.spec
            if DEVICE_SCOPES_KEY in spec:
                spec = dict(spec)
                # A native-local fence identifies a process, not exclusive ownership of host devices.
                if self.execution_backend == "eyvan-native" and isinstance(
                    ex, (NativeRemoteExecutor, NativeSliceExecutor)
                ):
                    rank = None if isinstance(ex, NativeSliceExecutor) else 0
                    restrict_device_scopes(spec, cell_id=cell_id, rank=rank)
                else:
                    spec.pop(DEVICE_SCOPES_KEY)
            rid = ex.submit(spec, context)
            return rid, lambda _stale: ex.retire(rid, rollback_context(context))

        return self._run_fenced_submit(
            cell_id,
            request.spec,
            self.state.workload_submission(workload_id, cell_id, remote_id, context.generation, context.fencing_token),
            lambda p: self._retire_predecessor(workload_id, cell_id, context, p),
            lambda: self.state.clear_workload_predecessors(workload_id, context.generation, context.fencing_token),
            _launch,
            label="launched execution",
        )

    @staticmethod
    def _gang_member_key(member: _m.GangWorkloadMember, *, include_idempotency_key: bool) -> GangMemberKey:
        m = member.mutation
        key = (member.cell_id, member.agent_endpoint, m.generation, m.fencing_token)
        return (*key, m.idempotency_key) if include_idempotency_key else key

    @classmethod
    def _ordered_gang_members(cls, members: tp.Sequence[_m.GangWorkloadMember]) -> tuple[_m.GangWorkloadMember, ...]:
        ordered = tuple(sorted(members, key=lambda m: m.cell_id))
        if len(ordered) < 2:
            raise ValueError("native workload gang requires at least two member cells")
        if len({m.cell_id for m in ordered}) != len(ordered):
            raise ValueError("native workload gang member cells must be unique")
        if len({m.agent_endpoint for m in ordered}) != 1:
            raise ValueError("native workload gang members must use the same agent_endpoint")
        if len({m.mutation.generation for m in ordered}) != 1:
            raise ValueError("native workload gang member generations must match")
        return ordered

    @classmethod
    def _parse_gang_members(cls, raw_members: object, error_detail: str) -> tuple[_m.GangWorkloadMember, ...]:
        if not isinstance(raw_members, list):
            raise StaleMutationError(error_detail)
        try:
            return cls._ordered_gang_members(tuple(_m.GangWorkloadMember.model_validate(m) for m in raw_members))
        except Exception as exc:
            raise StaleMutationError(error_detail) from exc

    def _gang_resolver(self) -> tp.Callable[[tp.Sequence[NativeGangCell]], GangExecutionDriver]:
        if not callable(resolver := getattr(self.executors, "resolve_gang", None)):
            raise ValueError(f"execution backend {self.execution_backend!r} does not support native workload gangs")
        return resolver

    def _gang_cells(self, members: tp.Sequence[_m.GangWorkloadMember]) -> tuple[NativeGangCell, ...]:
        self._gang_resolver()
        cells = []
        for member in self._ordered_gang_members(members):
            obs = self.capacity.observe(member.cell_id)
            if obs.cell_id != member.cell_id:
                raise StaleMutationError(
                    f"native gang observation belongs to {obs.cell_id!r}, not member {member.cell_id!r}"
                )
            actual_ep = obs.metadata.get("agent_endpoint")
            if isinstance(actual_ep, str) and actual_ep.strip() and actual_ep != member.agent_endpoint:
                raise StaleMutationError(f"native gang member {member.cell_id!r} changed agent endpoint after placement")
            cells.append(
                NativeGangCell(member.cell_id, obs, _context(_m.WorkloadMutationRequest(mutation=member.mutation)))
            )
        return tuple(cells)

    def _gang_executor(self, members: tp.Sequence[_m.GangWorkloadMember]) -> GangExecutionDriver:
        return self._gang_resolver()(self._gang_cells(members))

    @contextmanager
    def _with_gang_executor(self, members: tp.Sequence[_m.GangWorkloadMember]) -> tp.Iterator[GangExecutionDriver]:
        executor = self._gang_executor(members)
        try:
            yield executor
        finally:
            executor.close()

    @contextmanager
    def _with_verified_gang(
        self,
        coordinator_cell_id: str,
        workload_id: str,
        remote_id: str,
        supplied: tp.Sequence[_m.GangWorkloadMember],
    ) -> tp.Iterator[tuple[tuple[_m.GangWorkloadMember, ...], GangExecutionDriver]]:
        stored = self._stored_gang_members(coordinator_cell_id, workload_id, remote_id)
        ordered = self._ordered_gang_members(supplied)
        if tuple(self._gang_member_key(m, include_idempotency_key=False) for m in ordered) != tuple(
            self._gang_member_key(m, include_idempotency_key=False) for m in stored
        ):
            raise StaleMutationError("native workload gang mutation does not own every member fence")
        with self._with_gang_executor(ordered) as executor:
            yield ordered, executor

    def _rollback_gang(self, cells: tuple[NativeGangCell, ...], remote_id: str) -> None:
        executor = self._gang_resolver()(tuple(replace(c, context=rollback_context(c.context)) for c in cells))
        try:
            executor.retire(remote_id)
        finally:
            executor.close()

    def _stored_gang_members(
        self, coordinator_cell_id: str, workload_id: str, remote_id: str
    ) -> tuple[_m.GangWorkloadMember, ...]:
        fence = self.state.workload_fence(workload_id)
        if not isinstance(fence, dict) or fence.get("kind") != "gang":
            raise StaleMutationError(f"workload {workload_id!r} is not owned by a native workload gang")
        if fence.get("coordinator_cell_id") != coordinator_cell_id or fence.get("remote_id") != remote_id:
            raise StaleMutationError(f"native workload gang no longer owns {workload_id!r}")
        return self._parse_gang_members(
            fence.get("members"), f"native workload gang {workload_id!r} has invalid member state"
        )

    def _retire_gang_predecessor(
        self,
        workload_id: str,
        coordinator_cell_id: str,
        generation: int,
        predecessor: JsonObject,
        correlation_id: str | None = None,
    ) -> None:
        if predecessor.get("kind") != "gang":
            self._retire_predecessor(
                workload_id,
                coordinator_cell_id,
                MutationContext(
                    f"supersede:{workload_id}:{generation}",
                    generation,
                    f"gang:{coordinator_cell_id}:{generation}",
                    correlation_id=correlation_id,
                ),
                predecessor,
            )
            return
        remote_id = predecessor.get("remote_id")
        if not isinstance(remote_id, str) or not remote_id:
            raise StaleMutationError(f"workload {workload_id!r} has an invalid predecessor gang fence")
        prior = self._parse_gang_members(
            predecessor.get("members"), f"workload {workload_id!r} has an invalid predecessor gang fence"
        )
        retire_members = tuple(
            m.model_copy(
                update={
                    "mutation": m.mutation.model_copy(
                        update={
                            "idempotency_key": f"supersede:{workload_id}:{generation}:{m.cell_id}",
                            "correlation_id": correlation_id,
                        }
                    )
                }
            )
            for m in prior
        )
        with self._with_gang_executor(retire_members) as executor:
            executor.retire(remote_id)
            _assert_quiescent(_retire_observation(executor.status(remote_id)).status, f"predecessor gang {remote_id!r}")

    def submit_gang(self, coordinator_cell_id: str, request: _m.GangWorkloadRequest) -> _m.WorkloadObservation:
        members = self._ordered_gang_members(request.members)
        if coordinator_cell_id != members[0].cell_id:
            raise InvalidWorkloadRequestError(
                "native workload gang coordinator must be the lexicographically first member cell"
            )
        workload_id = _extract_workload_id(request.spec)
        if not isinstance(sub_id := request.spec.get("submission_id"), str) or not sub_id.strip():
            raise InvalidWorkloadRequestError("native workload gang requires a non-empty submission_id")
        expected_remote_id = sub_id.strip()
        member_payload = tuple(model_json(m) for m in members)
        generation = members[0].mutation.generation
        corr_id = members[0].mutation.correlation_id
        submitted_executor: GangExecutionDriver | None = None

        def _launch() -> tuple[str, tp.Callable[[bool], None]]:
            nonlocal submitted_executor
            launch_cells = self._gang_cells(members)
            ex = submitted_executor = self._gang_resolver()(launch_cells)
            rid = ex.submit(request.spec)
            if rid != expected_remote_id:
                prefix = f"native workload gang returned unexpected remote ID {rid!r}; expected {expected_remote_id!r}"
                try:
                    ex.retire(rid)
                except BaseException as cleanup_exc:
                    raise RuntimeError(f"{prefix}; the launched gang could not be retired") from cleanup_exc
                raise RuntimeError(f"{prefix}; the launched gang was retired")
            return rid, lambda stale: ex.retire(rid) if stale else self._rollback_gang(launch_cells, rid)

        return self._run_fenced_submit(
            coordinator_cell_id,
            request.spec,
            self.state.gang_workload_submission(
                workload_id,
                remote_id=expected_remote_id,
                coordinator_cell_id=coordinator_cell_id,
                members=member_payload,
            ),
            lambda p: self._retire_gang_predecessor(
                workload_id, coordinator_cell_id, generation, p, correlation_id=corr_id
            ),
            lambda: self.state.clear_gang_workload_predecessors(workload_id, members=member_payload),
            _launch,
            label="launched gang execution",
            cleanup=lambda: submitted_executor.close() if submitted_executor is not None else None,
        )

    def gang_workload(self, coordinator_cell_id: str, workload_id: str, remote_id: str) -> _m.WorkloadObservation:
        members = self._stored_gang_members(coordinator_cell_id, workload_id, remote_id)
        with self._with_gang_executor(members) as executor:
            obs = _workload_observation(executor.status(remote_id))
            sources: tp.Iterable[object] = (
                (executor, *(self._executor(m.cell_id) for m in members))
                if callable(getattr(self.executors, "resolve", None))
                else (executor,)
            )
            return _attach_checkpoint_uri(obs, remote_id, sources)

    def stop_gang(
        self, coordinator_cell_id: str, workload_id: str, remote_id: str, request: _m.GangWorkloadMutationRequest
    ) -> _m.WorkloadObservation:
        with self._with_verified_gang(coordinator_cell_id, workload_id, remote_id, request.members) as (_, executor):
            executor.stop(remote_id)
        return _m.WorkloadObservation(remote_id=remote_id, status=ExecutionWorkloadStatus.STOPPING)

    def retire_gang(
        self, coordinator_cell_id: str, workload_id: str, remote_id: str, request: _m.GangWorkloadMutationRequest
    ) -> _m.WorkloadObservation:
        with self._with_verified_gang(coordinator_cell_id, workload_id, remote_id, request.members) as (_, executor):
            executor.retire(remote_id)
            return _retire_observation(executor.status(remote_id))

    def checkpoint_gang(
        self,
        coordinator_cell_id: str,
        workload_id: str,
        remote_id: str,
        members: tp.Sequence[_m.GangWorkloadMember],
        *,
        hook: str,
        output_uri: str | None,
        context: MutationContext,
    ) -> _m.WorkloadObservation:
        with self._with_verified_gang(coordinator_cell_id, workload_id, remote_id, members) as (_, executor):
            checkpoint_id = executor.checkpoint(remote_id, hook=hook, output_uri=output_uri, context=context)
        return _m.WorkloadObservation(
            remote_id=checkpoint_id, status=ExecutionWorkloadStatus.CHECKPOINTING, checkpoint_uri=output_uri
        )

    def reclaim_notice_gang(
        self, coordinator_cell_id: str, workload_id: str, remote_id: str, request: _m.GangReclaimNoticeRequest
    ) -> _m.WorkloadObservation:
        notice_payload = _rc.reclaim_notice_payload(request, default_workload_id=workload_id)
        with self._with_verified_gang(coordinator_cell_id, workload_id, remote_id, request.members) as (
            members,
            executor,
        ):
            if callable(notifier := getattr(executor, "notify_reclaim", None)):
                notifier(remote_id, notice=notice_payload, grace_s=request.grace_seconds)
            else:
                delivered = False
                if callable(getattr(self.executors, "resolve", None)):
                    for m in members:
                        if callable(cell_notifier := getattr(self._executor(m.cell_id), "notify_reclaim", None)):
                            ctx = _context(_m.WorkloadMutationRequest(mutation=m.mutation))
                            cell_notifier(remote_id, notice=notice_payload, grace_s=request.grace_seconds, context=ctx)
                            delivered = True
                if not delivered:
                    msg = f"execution backend {self.execution_backend!r} does not support graceful gang reclaim notices"
                    raise UnsupportedCapabilityError(msg)
        return _reclaim_obs(remote_id, request.checkpoint_uri, gang=True)

    def gang_logs(self, coordinator_cell_id: str, workload_id: str, remote_id: str) -> str:
        with self._with_gang_executor(self._stored_gang_members(coordinator_cell_id, workload_id, remote_id)) as ex:
            return ex.logs(remote_id)

    def stage_asset(self, cell_id: str, request: _m.CellStageActionRequest) -> _m.CellStageActionResult:
        if self.stager is None and self.execution_backend not in _REMOTE_STAGING_EXECUTION_BACKENDS:
            msg = f"execution backend {self.execution_backend!r} does not stage assets on this agent's host"
            raise UnsupportedCapabilityError(msg)
        obs = self.capacity.observe(cell_id)
        gen = request.mutation.generation
        if obs.state is CapacityStatus.ABSENT:
            raise StaleMutationError(f"cell {cell_id!r} does not exist on this agent")
        if obs.generation != gen:
            raise StaleMutationError(
                f"staging generation {gen} does not own cell {cell_id!r} generation {obs.generation}"
            )
        stager = self.stager if self.stager is not None else self._remote_stager(cell_id, obs)
        result = _rc.dispatch_stage_action(stager, cell_id, request.action, request.asset, max_bytes=request.max_bytes)
        if request.action is not _m.CellStageAction.MEASURE and result.verdict is AssetStageVerdict.OK:
            if (cur := self._staging_fence(cell_id)) != gen:
                raise StaleMutationError(f"staging generation {gen} no longer owns cell {cell_id!r} generation {cur}")
        return _rc.stage_result_to_wire(request.asset, request.action, result)

    def _remote_stager(self, cell_id: str, observation: CellObservation) -> CellStageDriver:
        driver = self.executors.resolve(cell_id, observation)
        if isinstance(driver, MultiHostStageCapableDriver):
            return driver.asset_stage_driver(
                generation=observation.generation, fence=lambda: self._staging_fence(cell_id)
            )
        if not isinstance(driver, AssetStageDriver):
            raise UnsupportedCapabilityError(
                f"the {self.execution_backend!r} execution driver for cell {cell_id!r} does not stage assets"
            )
        return driver

    def _staging_fence(self, cell_id: str) -> int:
        obs = self.capacity.observe(cell_id)
        if obs.state is CapacityStatus.ABSENT:
            raise StaleMutationError(f"cell {cell_id!r} no longer exists on this agent")
        return obs.generation

    def _executor(self, cell_id: str) -> ExecutionDriver:
        return self.executors.resolve(cell_id, self.capacity.observe(cell_id))

    def _require_driver(self, cell_id: str, protocol: type[_D], capability: str) -> _D:
        executor = self._executor(cell_id)
        if not isinstance(executor, protocol):
            raise UnsupportedCapabilityError(f"execution backend {self.execution_backend!r} {capability}")
        return executor

    def _retire_predecessor(
        self, workload_id: str, target_cell_id: str, context: MutationContext, predecessor: JsonObject
    ) -> None:
        cell_id = predecessor.get("cell_id")
        remote_id = predecessor.get("remote_id")
        generation = predecessor.get("generation")
        fencing_token = predecessor.get("fencing_token")
        if not (
            isinstance(cell_id, str)
            and isinstance(remote_id, str)
            and _rc.is_strict_int(generation)
            and isinstance(fencing_token, str)
        ):
            raise StaleMutationError(f"workload {workload_id!r} has an invalid predecessor fence")
        pred_ctx = MutationContext(
            f"supersede:{workload_id}:{context.generation}",
            generation,
            fencing_token,
            correlation_id=context.correlation_id,
        )
        if cell_id != target_cell_id:
            mut = _m.MutationModel(
                idempotency_key=pred_ctx.idempotency_key,
                generation=pred_ctx.generation,
                fencing_token=pred_ctx.fencing_token,
                correlation_id=pred_ctx.correlation_id,
            )
            self._remote_retire(cell_id, remote_id, _m.WorkloadMutationRequest(mutation=mut))
            return
        executor = self._executor(cell_id)
        executor.retire(remote_id, pred_ctx)
        _assert_quiescent(
            _retire_observation(executor.status(remote_id)).status, f"predecessor {remote_id!r} on cell {cell_id!r}"
        )

    def _retire_on_source_agent(self, cell_id: str, remote_id: str, request: _m.WorkloadMutationRequest) -> None:
        obs = self.capacity.observe(cell_id)
        endpoint = obs.metadata.get("agent_endpoint")
        if not isinstance(endpoint, str) or not endpoint.strip():
            if obs.state in DEFINITIVE_CAPACITY_LOSS_STATUSES:
                return
            raise RuntimeError(f"cell {cell_id!r} has no agent endpoint for remote retirement")
        from eyvan.worker.agent.client import CellAgentClient

        mtls: MutualTlsFiles | None = None
        if self.settings.mutual_tls_client_enabled:
            mtls = self.settings.mutual_tls_files()
            if not mtls.has_trust_anchor or not mtls.has_identity:
                raise MutualTlsConfigurationError(
                    "an enabled mutual TLS client requires a trust bundle, certificate and private key"
                )
        client = CellAgentClient(
            endpoint, token=self.settings.agent_shared_secret, **({"mtls": mtls} if mtls is not None else {})
        )
        try:
            report = client.retire(cell_id, remote_id, request)
        finally:
            client.close()
        if report.status not in _rc.QUIESCENT_RETIRE_STATUSES:
            raise RuntimeError(
                f"cell {cell_id!r} still reports workload {remote_id!r} as {report.status} after retirement"
            )

    def retire(self, cell_id: str, remote_id: str, request: _m.WorkloadMutationRequest) -> _m.WorkloadObservation:
        executor = self._executor(cell_id)
        executor.retire(remote_id, _context(request))
        return _retire_observation(executor.status(remote_id))

    def workload(self, cell_id: str, remote_id: str) -> _m.WorkloadObservation:
        executor = self._executor(cell_id)
        return _attach_checkpoint_uri(_workload_observation(executor.status(remote_id)), remote_id, (executor,))

    def _probe_fence(self, cell_id: str, remote_id: str, request: DeviceProbeRequest) -> str | None:
        scope = request.scopes[0]
        if not scope.workload_id:
            return None
        try:
            fence = self.state.workload_fence(scope.workload_id)
            if not isinstance(fence, dict) or fence.get("remote_id") != remote_id:
                return None
            if type(fence.get("generation")) is not int or fence["generation"] != scope.workload_generation:
                return None
            if fence.get("kind") == "gang":
                members = self._parse_gang_members(fence.get("members"), "invalid device probe gang")
                if members[0].cell_id != fence.get("coordinator_cell_id"):
                    return None
                for member in members:
                    if member.cell_id == cell_id and member.mutation.generation == scope.workload_generation:
                        return member.mutation.fencing_token
                return None
            if fence.get("kind", "single") != "single" or fence.get("cell_id") != cell_id:
                return None
            token = fence.get("fencing_token")
            return token if isinstance(token, str) and token else None
        except (OSError, RuntimeError, ValueError):
            return None

    def device_metrics(self, cell_id: str, remote_id: str, request: DeviceProbeRequest) -> list[DeviceSample]:
        request.check_target(remote_id, cell_id=cell_id)
        if self.execution_backend != "eyvan-native":
            return []
        if not (token := self._probe_fence(cell_id, remote_id, request)):
            return []
        observation = self.capacity.observe(cell_id)
        if observation.cell_id != cell_id or observation.state not in READY_CAPACITY_STATUSES:
            return []
        executor = self.executors.resolve(cell_id, observation)
        if not isinstance(executor, (NativeRemoteExecutor, NativeSliceExecutor)):
            return []
        samples = executor.device_metrics(remote_id, request.scopes, fencing_token=token)
        if not samples or self._probe_fence(cell_id, remote_id, request) != token:
            return []
        return matching_samples(request.scopes, samples)

    def reclaim_notice(self, cell_id: str, remote_id: str, request: _m.ReclaimNoticeRequest) -> _m.WorkloadObservation:
        executor = self._executor(cell_id)
        if not callable(notifier := getattr(executor, "notify_reclaim", None)):
            raise UnsupportedCapabilityError(
                f"execution backend {self.execution_backend!r} does not support graceful reclaim notices"
            )
        notifier(
            remote_id,
            notice=_rc.reclaim_notice_payload(request),
            grace_s=request.grace_seconds,
            context=_context(request),
        )
        return _reclaim_obs(remote_id, request.checkpoint_uri)

    def stop(self, cell_id: str, remote_id: str, request: _m.WorkloadMutationRequest) -> _m.WorkloadObservation:
        self._executor(cell_id).stop(remote_id, _context(request))
        return _m.WorkloadObservation(remote_id=remote_id, status=ExecutionWorkloadStatus.STOPPING)

    def checkpoint(self, cell_id: str, remote_id: str, request: _m.CheckpointRequest) -> _m.WorkloadObservation:
        checkpoint_job_id = self._executor(cell_id).checkpoint(
            remote_id, hook=request.hook, output_uri=request.output_uri, context=_context(request)
        )
        return _m.WorkloadObservation(
            remote_id=checkpoint_job_id, status=ExecutionWorkloadStatus.CHECKPOINTING, checkpoint_uri=request.output_uri
        )

    def logs(self, cell_id: str, remote_id: str) -> str:
        return self._executor(cell_id).logs(remote_id)

    def exec_in_workload(
        self,
        cell_id: str,
        remote_id: str,
        command: tp.Sequence[str],
        *,
        timeout_s: float = 30.0,
        runtime_rank: int | None = None,
    ) -> JsonObject:
        if not self.capacity.capabilities().supports_exec:
            raise UnsupportedCapabilityError(
                "this fleet does not permit exec; set EYVAN_CAPACITY_SUPPORTS_EXEC=1 on the cell agent to allow it"
            )
        executor = self._require_driver(cell_id, ExecCapableExecutionDriver, "cannot exec beside a workload")
        if not command:
            raise InvalidWorkloadRequestError("exec requires a command")
        if runtime_rank is not None:
            if isinstance(executor, RankedExecCapableExecutionDriver):
                return executor.exec_in_workload_rank(
                    remote_id, list(command), timeout_s=timeout_s, runtime_rank=runtime_rank
                )
            raise UnsupportedCapabilityError("execution backend cannot select an exact runtime rank")
        return executor.exec_in_workload(remote_id, list(command), timeout_s=timeout_s)

    def log_page(self, cell_id: str, remote_id: str, *, after: str = "", limit: int = 200) -> JsonObject:
        executor = self._require_driver(cell_id, StructuredLogExecutionDriver, "does not expose structured logs")
        return _rc.log_page_to_wire(executor.log_page(remote_id, after=after, limit=limit))

    def process_status(self, cell_id: str, remote_id: str) -> JsonObject:
        return self._require_driver(
            cell_id, IntrospectableExecutionDriver, "does not expose process introspection"
        ).process_status(remote_id)
