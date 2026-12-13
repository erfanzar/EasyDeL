# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fenced managed asset staging and eviction, one cell at a time."""

from __future__ import annotations

import hashlib
import typing as tp
import uuid
from datetime import datetime

import httpx

from eyvan._internal.observability import trace_span
from eyvan.capacity.stage_policy import CellStagePolicy
from eyvan.records import (
    MAX_CELL_STAGE_ASSET_LENGTH,
    CellRecord,
    CellStageRecord,
    CellStageState,
    CellState,
    LeaseRecord,
    WorkloadRecord,
    utcnow,
)
from eyvan.server.controller._support import (
    _LIVE_WORKLOAD_STATES,
    _NON_DELETED_CELL_STATES,
    load_missing_records,
    logger,
)
from eyvan.server.service.stage import (
    MAX_STAGE_ACTIONS_PER_PASS,
    CellStageError,
    CellStageEvictionPlan,
    CellStageExecutor,
    CellStageInconclusiveError,
    CellStageMeasurement,
    CellStageRefusedError,
    CellStageRequest,
    CellStageStaleError,
    StageOutcome,
    declared_assets_on_cell,
    plan_eviction,
    stage_headroom_bytes,
)
from eyvan.server.service.state import ACTIVE_LEASE_STATES
from eyvan.worker.agent.client import (
    CellAgentClient,
    CellAgentStagingUnsupportedError,
    CellAgentStaleMutationError,
    CellAgentUnavailableError,
)
from eyvan.worker.agent.models import (
    CellStageAction,
    CellStageActionRequest,
    CellStageActionResult,
    CellStageVerdict,
    MutationModel,
)

_STAGEABLE_CELL_STATES = frozenset({CellState.READY})


class CellStageUnsupportedError(CellStageError):
    """No staging executor exists for this cell, so no action was attempted."""


def _measurement(result: CellStageActionResult) -> CellStageMeasurement:
    if result.verdict is CellStageVerdict.REFUSED:
        raise CellStageRefusedError(result.detail or f"the agent refused to stage {result.asset!r}")
    if result.verdict is CellStageVerdict.INCONCLUSIVE:
        raise CellStageInconclusiveError(result.detail or f"staging {result.asset!r} ended without an answer")
    return CellStageMeasurement(size_bytes=result.size_bytes, digest=result.digest, detail=result.detail)


class CellAgentStageExecutor:
    """Reach a fleet's cell agents to stage, measure, and evict named assets."""

    def __init__(
        self,
        cells: tp.Mapping[str, CellRecord],
        agent: tp.Callable[[CellRecord], CellAgentClient],
    ) -> None:
        self._cells = dict(cells)
        self._agent = agent

    def _client(self, request: CellStageRequest) -> tuple[CellRecord, CellAgentClient]:
        cell = self._cells.get(request.cell_id)
        if cell is None or cell.generation != request.cell_generation:
            raise CellStageStaleError(f"cell {request.cell_id!r} is no longer at generation {request.cell_generation}")
        if not cell.endpoint:
            raise CellStageUnsupportedError(f"cell {request.cell_id!r} has no agent endpoint to stage through")
        try:
            return cell, self._agent(cell)
        except (RuntimeError, ValueError) as exc:
            raise CellStageUnsupportedError(f"cell {request.cell_id!r} has no reachable agent: {exc}") from exc

    def _act(self, request: CellStageRequest, action: CellStageAction) -> CellStageActionResult:
        cell, client = self._client(request)
        fingerprint = hashlib.sha256(request.asset.encode("utf-8")).hexdigest()[:32]
        wire = CellStageActionRequest(
            mutation=MutationModel(
                idempotency_key=f"stage:{action.value}:{request.cell_generation}:{fingerprint}",
                generation=request.cell_generation,
                fencing_token=request.fencing_token,
            ),
            action=action,
            asset=request.asset,
            max_bytes=request.max_bytes,
        )
        try:
            return client.stage_asset(cell.id, wire)
        except CellAgentStagingUnsupportedError as exc:
            raise CellStageUnsupportedError(str(exc)) from exc
        except CellAgentStaleMutationError as exc:
            raise CellStageStaleError(str(exc)) from exc
        except CellAgentUnavailableError as exc:
            raise CellStageInconclusiveError(str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if 400 <= status < 500:
                raise CellStageRefusedError(f"the cell agent rejected this staging request: HTTP {status}") from exc
            raise CellStageInconclusiveError(f"the cell agent answered HTTP {status}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise CellStageInconclusiveError(f"the cell agent could not be asked: {exc}") from exc

    def measure(self, request: CellStageRequest) -> CellStageMeasurement:
        return _measurement(self._act(request, CellStageAction.MEASURE))

    def stage(self, request: CellStageRequest) -> CellStageMeasurement:
        return _measurement(self._act(request, CellStageAction.STAGE))

    def evict(self, request: CellStageRequest) -> None:
        _measurement(self._act(request, CellStageAction.EVICT))


class _ControllerStaging:
    """Managed asset staging and eviction for leader-owned cells."""

    def _stage_policy(self) -> CellStagePolicy:
        return self.settings.cell_stage_policy()

    def _stage_fence(self, cell: CellRecord) -> str:
        return f"cell:{cell.id}:{cell.generation}"

    def _resolved_stage_executor(self, cells: tp.Mapping[str, CellRecord]) -> CellStageExecutor:
        if self._stage_executor is not None:
            return self._stage_executor
        return CellAgentStageExecutor(cells, self._agent_factory)

    async def stage_cell_assets_once(self, *, now: datetime | None = None) -> dict[str, int]:
        """Materialize assets declared by running workloads onto the cells they hold."""

        policy = self._stage_policy()
        outcome = StageOutcome()
        if not policy.enabled:
            return outcome.as_counts()
        moment = now or utcnow()
        async with self._read_session() as transaction:
            known = {cell.id: cell for cell in await transaction.list_cells(states=_NON_DELETED_CELL_STATES)}
            leases = await transaction.list_leases(states=ACTIVE_LEASE_STATES)
            workloads = await transaction.list_workloads(states=_LIVE_WORKLOAD_STATES)
            stages = await transaction.list_cell_stages()
            await load_missing_records(known, {stage.cell_id for stage in stages}, transaction.get_cell)
        executor = self._resolved_stage_executor(known)
        stageable = {cell_id: cell for cell_id, cell in known.items() if cell.state in _STAGEABLE_CELL_STATES}
        wanted = _desired_stages(stageable, workloads, leases)
        by_cell: dict[str, list[CellStageRecord]] = {}
        for stage in stages:
            by_cell.setdefault(stage.cell_id, []).append(stage)

        for cell_id, held in sorted(by_cell.items()):
            await self._discard_superseded_stages(cell_id, known.get(cell_id), held, outcome)
        for cell_id, assets in sorted(wanted.items()):
            cell = stageable[cell_id]
            for asset in sorted(assets):
                if outcome.exhausted():
                    outcome.capped = 1
                    logger.info("cell staging reached its %s action budget for this pass", MAX_STAGE_ACTIONS_PER_PASS)
                    return outcome.as_counts()
                with trace_span("eyvan.cell_stage", cell=cell_id, asset=asset):
                    await self._stage_one_asset(
                        cell, asset, executor=executor, policy=policy, now=moment, outcome=outcome
                    )
        return outcome.as_counts()

    async def _discard_superseded_stages(
        self,
        cell_id: str,
        cell: CellRecord | None,
        stages: tp.Sequence[CellStageRecord],
        outcome: StageOutcome,
    ) -> None:
        """Delete ledger rows belonging to superseded or removed cell generations."""

        for stage in stages:
            if cell is not None and stage.cell_generation == cell.generation:
                continue
            async with self.repository.transaction() as transaction:
                current = await transaction.get_cell(cell_id)
                stored = await transaction.get_cell_stage(cell_id, stage.asset)
                if stored is None or (current is not None and stored.cell_generation >= current.generation):
                    continue
                await transaction.delete_cell_stage(cell_id, stored.asset)
            outcome.superseded += 1
            logger.info(
                "discarded stage %s on cell %s: recorded generation %s, cell is now %s",
                stage.asset,
                cell_id,
                stage.cell_generation,
                "absent" if cell is None else cell.generation,
            )

    async def _run_stage_rpc(
        self,
        verb: str,
        fn: tp.Callable[[CellStageRequest], CellStageMeasurement],
        request: CellStageRequest,
        *,
        outcome: StageOutcome,
        now: datetime,
        inconclusive_bytes: int,
        charge_attempt: bool,
        unsupported_level: int,
    ) -> CellStageMeasurement | None:
        """Execute measure/stage off-thread and classify fence, refusal, and inconclusive errors."""

        try:
            return await self._run_blocking(fn, request)
        except CellStageUnsupportedError as exc:
            logger.log(unsupported_level, "no staging executor for cell %s: %s", request.cell_id, exc)
        except CellStageStaleError as exc:
            logger.info("%s %s on cell %s was fenced out: %s", verb, request.asset, request.cell_id, exc)
        except CellStageRefusedError as exc:
            outcome.blocked += 1
            await self._record_stage(request, state=CellStageState.BLOCKED, reserved_bytes=0, detail=str(exc), now=now)
        except (CellStageInconclusiveError, OSError) as exc:
            outcome.inconclusive += 1
            await self._record_stage(
                request,
                state=CellStageState.UNKNOWN,
                reserved_bytes=inconclusive_bytes,
                detail=str(exc),
                now=now,
                charge_attempt=charge_attempt,
            )
        return None

    async def _stage_one_asset(
        self,
        cell: CellRecord,
        asset: str,
        *,
        executor: CellStageExecutor,
        policy: CellStagePolicy,
        now: datetime,
        outcome: StageOutcome,
    ) -> None:
        """Reserve, fetch, and confirm one asset on one cell without holding locks over I/O."""

        async with self.repository.transaction() as transaction:
            current = await transaction.get_cell(cell.id)
            if current is None or current.generation != cell.generation or current.state not in _STAGEABLE_CELL_STATES:
                return
            existing = await transaction.get_cell_stage(cell.id, asset)
            if existing is not None and existing.cell_generation == current.generation:
                if existing.state is CellStageState.STAGED:
                    await transaction.put_cell_stage(existing.model_copy(update={"last_used_at": now}))
                    return
                if existing.state in {CellStageState.BLOCKED, CellStageState.EVICTING}:
                    return
                if existing.attempts >= policy.max_attempts:
                    await transaction.put_cell_stage(
                        existing.model_copy(
                            update={
                                "state": CellStageState.BLOCKED,
                                "confirmed_at": None,
                                "detail": f"staging stopped after {existing.attempts} attempts; presence is unknown",
                                "updated_at": now,
                            }
                        )
                    )
                    outcome.blocked += 1
                    return
            live = await transaction.list_cell_stages(cell_id=cell.id)
            headroom = stage_headroom_bytes(live, cell=current, policy=policy, excluding=asset)
        if headroom <= 0:
            outcome.refused_by_budget += 1
            return

        request = CellStageRequest(
            cell_id=cell.id,
            asset=asset,
            cell_generation=cell.generation,
            fencing_token=self._stage_fence(cell),
            max_bytes=headroom,
        )
        outcome.actions += 1
        measured = await self._run_stage_rpc(
            "measuring",
            executor.measure,
            request,
            outcome=outcome,
            now=now,
            inconclusive_bytes=0,
            charge_attempt=True,
            unsupported_level=10,  # logging.DEBUG
        )
        if measured is None:
            return
        if measured.size_bytes > headroom:
            outcome.refused_by_budget += 1
            await self._record_stage(
                request,
                state=CellStageState.BLOCKED,
                reserved_bytes=0,
                detail=f"asset needs {measured.size_bytes} bytes; this cell may admit {headroom}",
                now=now,
            )
            return

        if await self._reserve_stage(request, measured=measured, policy=policy, now=now) is None:
            outcome.refused_by_budget += 1
            return
        outcome.actions += 1
        written = await self._run_stage_rpc(
            "staging",
            executor.stage,
            request,
            outcome=outcome,
            now=now,
            inconclusive_bytes=measured.size_bytes,
            charge_attempt=False,
            unsupported_level=20,  # logging.INFO
        )
        if written is not None:
            await self._confirm_stage(request, written=written, now=now, outcome=outcome)

    async def _reserve_stage(
        self,
        request: CellStageRequest,
        *,
        measured: CellStageMeasurement,
        policy: CellStagePolicy,
        now: datetime,
    ) -> CellStageRecord | None:
        """Charge budget and attempt count before starting the remote fetch."""

        async with self.repository.transaction() as transaction:
            cell = await transaction.get_cell(request.cell_id)
            if cell is None or cell.generation != request.cell_generation:
                return None
            live = await transaction.list_cell_stages(cell_id=request.cell_id)
            headroom = stage_headroom_bytes(live, cell=cell, policy=policy, excluding=request.asset)
            if measured.size_bytes > headroom:
                return None
            existing = await transaction.get_cell_stage(request.cell_id, request.asset)
            if existing is not None and existing.cell_generation != request.cell_generation:
                existing = None
            if existing is not None and existing.state is CellStageState.EVICTING:
                return None
            reservation_bytes = max(measured.size_bytes, 0 if existing is None else existing.reserved_bytes)
            if reservation_bytes > headroom:
                return None
            reserved = CellStageRecord(
                cell_id=request.cell_id,
                asset=request.asset,
                cell_generation=request.cell_generation,
                state=CellStageState.STAGING,
                reserved_bytes=reservation_bytes,
                observed_bytes=None if existing is None else existing.observed_bytes,
                digest=measured.digest,
                last_used_at=now,
                attempts=(0 if existing is None else existing.attempts) + 1,
                detail=None,
                created_at=now if existing is None else existing.created_at,
                updated_at=now,
            )
            await transaction.put_cell_stage(reserved)
            return reserved

    async def _confirm_stage(
        self,
        request: CellStageRequest,
        *,
        written: CellStageMeasurement,
        now: datetime,
        outcome: StageOutcome,
    ) -> None:
        """Confirm a completed fetch if the cell generation and stage row still match."""

        async with self.repository.transaction() as transaction:
            cell = await transaction.get_cell(request.cell_id)
            if cell is None or cell.generation != request.cell_generation:
                logger.info(
                    "not recording stage %s: cell %s moved to generation %s",
                    request.asset,
                    request.cell_id,
                    None if cell is None else cell.generation,
                )
                return
            existing = await transaction.get_cell_stage(request.cell_id, request.asset)
            if (
                existing is None
                or existing.cell_generation != request.cell_generation
                or existing.state is CellStageState.EVICTING
            ):
                return
            await transaction.put_cell_stage(
                existing.model_copy(
                    update={
                        "state": CellStageState.STAGED,
                        "reserved_bytes": written.size_bytes,
                        "observed_bytes": written.size_bytes,
                        "digest": written.digest,
                        "confirmed_at": now,
                        "last_used_at": now,
                        "attempts": 0,
                        "detail": written.detail or None,
                        "updated_at": now,
                    }
                )
            )
        outcome.staged += 1

    @staticmethod
    def _owns_eviction(current: CellStageRecord | None, generation: int, operation: str) -> bool:
        return (
            current is not None
            and current.cell_generation == generation
            and current.state is CellStageState.EVICTING
            and current.detail is not None
            and current.detail.startswith(f"{operation}:")
        )

    async def _restore_stage(self, stored: CellStageRecord, *, now: datetime, operation: str) -> None:
        """Restore a stage row after an eviction that never ran or was fenced out."""

        async with self.repository.transaction() as transaction:
            cell = await transaction.get_cell(stored.cell_id)
            current = await transaction.get_cell_stage(stored.cell_id, stored.asset)
            if cell is None or cell.generation != stored.cell_generation:
                return
            if not self._owns_eviction(current, stored.cell_generation, operation):
                return
            await transaction.put_cell_stage(stored.model_copy(update={"updated_at": now}))

    async def _record_stage(
        self,
        request: CellStageRequest,
        *,
        state: CellStageState,
        reserved_bytes: int,
        detail: str,
        now: datetime,
        charge_attempt: bool = False,
    ) -> None:
        """Record an unproven or refused staging outcome, promoting to BLOCKED at max attempts."""

        policy = self._stage_policy()
        async with self.repository.transaction() as transaction:
            cell = await transaction.get_cell(request.cell_id)
            if cell is None or cell.generation != request.cell_generation:
                return
            existing = await transaction.get_cell_stage(request.cell_id, request.asset)
            if existing is not None and existing.cell_generation != request.cell_generation:
                existing = None
            if existing is not None and existing.state is CellStageState.EVICTING:
                return
            reserved_bytes = max(reserved_bytes, 0 if existing is None else existing.reserved_bytes)
            attempts = (0 if existing is None else existing.attempts) + int(charge_attempt)
            resolved = state
            if state is CellStageState.UNKNOWN and attempts >= policy.max_attempts:
                resolved = CellStageState.BLOCKED
                detail = f"{detail} (staging stopped after {attempts} attempts; presence is unknown)"
            await transaction.put_cell_stage(
                CellStageRecord(
                    cell_id=request.cell_id,
                    asset=request.asset,
                    cell_generation=request.cell_generation,
                    state=resolved,
                    reserved_bytes=reserved_bytes,
                    observed_bytes=None if existing is None else existing.observed_bytes,
                    digest=None if existing is None else existing.digest,
                    last_used_at=now,
                    attempts=attempts,
                    detail=detail[:2048],
                    created_at=now if existing is None else existing.created_at,
                    updated_at=now,
                )
            )

    async def _evict_cell_stages_phase(self) -> tuple[CellStageEvictionPlan, ...]:
        return await self.evict_cell_stages_once(dry_run=not self.settings.cell_stage_eviction_enabled)

    async def evict_cell_stages_once(
        self,
        *,
        dry_run: bool = True,
        now: datetime | None = None,
    ) -> tuple[CellStageEvictionPlan, ...]:
        """Plan bounded LRU evictions for over-budget cells, executing only when ``dry_run=False``."""

        policy = self._stage_policy()
        if not policy.enabled:
            return ()
        moment = now or utcnow()
        async with self._read_session() as transaction:
            stages = await transaction.list_cell_stages()
            if not stages:
                return ()
            cells = await transaction.list_cells(states=_NON_DELETED_CELL_STATES)
            leases = await transaction.list_leases(states=ACTIVE_LEASE_STATES)
            workloads = await transaction.list_workloads(states=_LIVE_WORKLOAD_STATES)
        executor = self._resolved_stage_executor({cell.id: cell for cell in cells})
        by_cell: dict[str, list[CellStageRecord]] = {}
        for stage in stages:
            by_cell.setdefault(stage.cell_id, []).append(stage)

        plans: list[CellStageEvictionPlan] = []
        actions = 0
        for cell in sorted(cells, key=lambda record: record.id):
            held = by_cell.get(cell.id)
            if not held:
                continue
            plan = plan_eviction(
                held,
                cell=cell,
                policy=policy,
                protected=declared_assets_on_cell(cell.id, workloads, leases)
                | {stage.asset for stage in held if stage.state is CellStageState.EVICTING},
            )
            plans.append(plan)
            if plan.shortfall_bytes:
                logger.warning(
                    "cell %s is %s bytes over its stage budget and remaining assets are protected, "
                    "blocked or have unresolved evictions; nothing was evicted",
                    cell.id,
                    plan.shortfall_bytes,
                )
            if dry_run or not plan.deletes_anything:
                continue
            if actions >= MAX_STAGE_ACTIONS_PER_PASS:
                logger.info("cell stage eviction reached its %s action budget", MAX_STAGE_ACTIONS_PER_PASS)
                continue
            with trace_span("eyvan.cell_stage_eviction", cell=cell.id):
                actions += await self._execute_eviction(
                    cell, plan, executor=executor, now=moment, max_actions=MAX_STAGE_ACTIONS_PER_PASS - actions
                )
        return tuple(plans)

    async def _execute_eviction(
        self,
        cell: CellRecord,
        plan: CellStageEvictionPlan,
        *,
        executor: CellStageExecutor,
        now: datetime,
        max_actions: int = MAX_STAGE_ACTIONS_PER_PASS,
    ) -> int:
        """Delete bounded eviction victims, re-checking live workload protection per victim."""

        actions = 0
        for victim in plan.victims:
            if actions >= max_actions:
                break
            async with self.repository.transaction() as transaction:
                current = await transaction.get_cell(cell.id)
                stored = await transaction.get_cell_stage(cell.id, victim.asset)
                if (
                    current is None
                    or current.generation != plan.cell_generation
                    or stored is None
                    or stored.cell_generation != plan.cell_generation
                    or stored.state is CellStageState.EVICTING
                ):
                    continue
                protected = declared_assets_on_cell(
                    cell.id,
                    await transaction.list_workloads(states=_LIVE_WORKLOAD_STATES),
                    await transaction.list_leases(states=ACTIVE_LEASE_STATES),
                )
                if victim.asset in protected:
                    logger.info("not evicting %s from cell %s: a running workload declared it", victim.asset, cell.id)
                    continue
                operation = f"eviction:{uuid.uuid4().hex}"
                await transaction.put_cell_stage(
                    stored.model_copy(
                        update={
                            "state": CellStageState.EVICTING,
                            "confirmed_at": None,
                            "detail": f"{operation}: in progress",
                            "updated_at": now,
                        }
                    )
                )
            request = CellStageRequest(
                cell_id=cell.id,
                asset=victim.asset,
                cell_generation=plan.cell_generation,
                fencing_token=self._stage_fence(cell),
                max_bytes=victim.reserved_bytes,
            )
            actions += 1
            try:
                await self._run_blocking(executor.evict, request)
            except (CellStageUnsupportedError, CellStageStaleError) as exc:
                if isinstance(exc, CellStageUnsupportedError):
                    logger.info("no staging executor for cell %s: %s", cell.id, exc)
                else:
                    logger.info("evicting %s from cell %s was fenced out: %s", victim.asset, cell.id, exc)
                await self._restore_stage(stored, now=now, operation=operation)
                continue
            except (CellStageInconclusiveError, OSError) as exc:
                logger.warning("eviction of %s from cell %s was inconclusive: %s", victim.asset, cell.id, exc)
                async with self.repository.transaction() as transaction:
                    current = await transaction.get_cell(cell.id)
                    pending = await transaction.get_cell_stage(cell.id, victim.asset)
                    if (
                        current is not None
                        and current.generation == plan.cell_generation
                        and pending is not None
                        and self._owns_eviction(pending, plan.cell_generation, operation)
                    ):
                        await transaction.put_cell_stage(
                            pending.model_copy(
                                update={
                                    "detail": f"{operation}: eviction was inconclusive: {exc}"[:2048],
                                    "attempts": pending.attempts + 1,
                                    "updated_at": now,
                                }
                            )
                        )
                continue
            async with self.repository.transaction() as transaction:
                current = await transaction.get_cell(cell.id)
                stored = await transaction.get_cell_stage(cell.id, victim.asset)
                if (
                    current is not None
                    and current.generation == plan.cell_generation
                    and self._owns_eviction(stored, plan.cell_generation, operation)
                ):
                    await transaction.delete_cell_stage(cell.id, victim.asset)
        return actions


def _desired_stages(
    cells: tp.Mapping[str, CellRecord],
    workloads: tp.Sequence[WorkloadRecord],
    leases: tp.Sequence[LeaseRecord],
) -> dict[str, set[str]]:
    """Derive desired asset stages per cell from live leases, skipping over-long names."""

    wanted: dict[str, set[str]] = {}
    for cell_id in cells:
        for asset in declared_assets_on_cell(cell_id, workloads, leases):
            if len(asset) > MAX_CELL_STAGE_ASSET_LENGTH:
                logger.warning(
                    "not staging an asset on cell %s: its name is %s characters and a stage row keys on %s",
                    cell_id,
                    len(asset),
                    MAX_CELL_STAGE_ASSET_LENGTH,
                )
                continue
            wanted.setdefault(cell_id, set()).add(asset)
    return wanted


__all__ = ("CellAgentStageExecutor", "CellStageUnsupportedError", "_ControllerStaging")
