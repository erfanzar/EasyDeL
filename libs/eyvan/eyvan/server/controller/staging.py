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

from eyvan import records as rec
from eyvan._internal.observability import trace_span
from eyvan.capacity.stage_policy import CellStagePolicy
from eyvan.server.controller._support import (
    _LIVE_WORKLOAD_STATES,
    _NON_DELETED_CELL_STATES,
    load_missing_records,
    logger,
)
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service import stage as _st
from eyvan.server.service.state import ACTIVE_LEASE_STATES
from eyvan.worker.agent import client as _ac
from eyvan.worker.agent import models as _am

_STAGEABLE_CELL_STATES = frozenset({rec.CellState.READY})
_SS = rec.CellStageState


class CellStageUnsupportedError(_st.CellStageError):
    """No staging executor exists for this cell, so no action was attempted."""


def _measurement(result: _am.CellStageActionResult) -> _st.CellStageMeasurement:
    if result.verdict is _am.CellStageVerdict.REFUSED:
        raise _st.CellStageRefusedError(result.detail or f"the agent refused to stage {result.asset!r}")
    if result.verdict is _am.CellStageVerdict.INCONCLUSIVE:
        raise _st.CellStageInconclusiveError(result.detail or f"staging {result.asset!r} ended without an answer")
    return _st.CellStageMeasurement(size_bytes=result.size_bytes, digest=result.digest, detail=result.detail)


class CellAgentStageExecutor:
    """Reach a fleet's cell agents to stage, measure, and evict named assets."""

    def __init__(
        self, cells: tp.Mapping[str, rec.CellRecord], agent: tp.Callable[[rec.CellRecord], _ac.CellAgentClient]
    ) -> None:
        self._cells = dict(cells)
        self._agent = agent

    def _client(self, req: _st.CellStageRequest) -> tuple[rec.CellRecord, _ac.CellAgentClient]:
        cell = self._cells.get(req.cell_id)
        if cell is None or cell.generation != req.cell_generation:
            raise _st.CellStageStaleError(f"cell {req.cell_id!r} is no longer at generation {req.cell_generation}")
        if not cell.endpoint:
            raise CellStageUnsupportedError(f"cell {req.cell_id!r} has no agent endpoint to stage through")
        try:
            return cell, self._agent(cell)
        except (RuntimeError, ValueError) as exc:
            raise CellStageUnsupportedError(f"cell {req.cell_id!r} has no reachable agent: {exc}") from exc

    def _act(self, req: _st.CellStageRequest, action: _am.CellStageAction) -> _am.CellStageActionResult:
        cell, client = self._client(req)
        fp = hashlib.sha256(req.asset.encode("utf-8")).hexdigest()[:32]
        wire = _am.CellStageActionRequest(
            mutation=_am.MutationModel(
                idempotency_key=f"stage:{action.value}:{req.cell_generation}:{fp}",
                generation=req.cell_generation,
                fencing_token=req.fencing_token,
            ),
            action=action,
            asset=req.asset,
            max_bytes=req.max_bytes,
        )
        try:
            return client.stage_asset(cell.id, wire)
        except _ac.CellAgentStagingUnsupportedError as exc:
            raise CellStageUnsupportedError(str(exc)) from exc
        except _ac.CellAgentStaleMutationError as exc:
            raise _st.CellStageStaleError(str(exc)) from exc
        except _ac.CellAgentUnavailableError as exc:
            raise _st.CellStageInconclusiveError(str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if 400 <= code < 500:
                raise _st.CellStageRefusedError(f"the cell agent rejected this staging request: HTTP {code}") from exc
            raise _st.CellStageInconclusiveError(f"the cell agent answered HTTP {code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise _st.CellStageInconclusiveError(f"the cell agent could not be asked: {exc}") from exc

    def measure(self, request: _st.CellStageRequest) -> _st.CellStageMeasurement:
        return _measurement(self._act(request, _am.CellStageAction.MEASURE))

    def stage(self, request: _st.CellStageRequest) -> _st.CellStageMeasurement:
        return _measurement(self._act(request, _am.CellStageAction.STAGE))

    def evict(self, request: _st.CellStageRequest) -> None:
        _measurement(self._act(request, _am.CellStageAction.EVICT))


def _build_stage_record(
    req: _st.CellStageRequest,
    existing: rec.CellStageRecord | None,
    *,
    state: rec.CellStageState,
    reserved_bytes: int,
    attempts: int,
    now: datetime,
    digest: str | None,
    detail: str | None,
) -> rec.CellStageRecord:
    return rec.CellStageRecord(
        cell_id=req.cell_id,
        asset=req.asset,
        cell_generation=req.cell_generation,
        state=state,
        reserved_bytes=reserved_bytes,
        observed_bytes=None if existing is None else existing.observed_bytes,
        digest=digest,
        last_used_at=now,
        attempts=attempts,
        detail=detail,
        created_at=now if existing is None else existing.created_at,
        updated_at=now,
    )


class _ControllerStaging:
    """Managed asset staging and eviction for leader-owned cells."""

    def _stage_policy(self) -> CellStagePolicy:
        return self.settings.cell_stage_policy()

    def _stage_fence(self, cell: rec.CellRecord) -> str:
        return f"cell:{cell.id}:{cell.generation}"

    def _resolved_stage_executor(self, cells: tp.Mapping[str, rec.CellRecord]) -> _st.CellStageExecutor:
        return (
            self._stage_executor
            if self._stage_executor is not None
            else CellAgentStageExecutor(cells, self._agent_factory)
        )

    def _stage_request(
        self, cell: rec.CellRecord, asset: str, *, generation: int, max_bytes: int
    ) -> _st.CellStageRequest:
        return _st.CellStageRequest(cell.id, asset, generation, self._stage_fence(cell), max_bytes)

    @staticmethod
    async def _load_fenced_stage(
        tx: RepositorySession, cell_id: str, asset: str, generation: int, *, require_existing: bool = False
    ) -> tuple[rec.CellRecord, rec.CellStageRecord | None] | None:
        cell = await tx.get_cell(cell_id)
        if cell is None or cell.generation != generation:
            return None
        existing = await tx.get_cell_stage(cell_id, asset)
        if existing is not None and existing.cell_generation != generation:
            existing = None
        if (require_existing and existing is None) or (existing is not None and existing.state is _SS.EVICTING):
            return None
        return cell, existing

    @staticmethod
    def _owns_eviction(cur: rec.CellStageRecord | None, generation: int, operation: str) -> bool:
        return (
            cur is not None
            and cur.cell_generation == generation
            and cur.state is _SS.EVICTING
            and cur.detail is not None
            and cur.detail.startswith(f"{operation}:")
        )

    async def _with_owned_eviction(
        self,
        cell_id: str,
        asset: str,
        generation: int,
        operation: str,
        fn: tp.Callable[[RepositorySession, rec.CellStageRecord], tp.Awaitable[None]],
    ) -> None:
        async with self.repository.transaction() as tx:
            cell = await tx.get_cell(cell_id)
            cur = await tx.get_cell_stage(cell_id, asset)
            if cell is not None and cell.generation == generation and self._owns_eviction(cur, generation, operation):
                assert cur is not None
                await fn(tx, cur)

    async def stage_cell_assets_once(self, *, now: datetime | None = None) -> dict[str, int]:
        policy = self._stage_policy()
        outcome = _st.StageOutcome()
        if not policy.enabled:
            return outcome.as_counts()
        moment = now or rec.utcnow()
        async with self._read_session() as tx:
            known = {c.id: c for c in await tx.list_cells(states=_NON_DELETED_CELL_STATES)}
            leases = await tx.list_leases(states=ACTIVE_LEASE_STATES)
            workloads = await tx.list_workloads(states=_LIVE_WORKLOAD_STATES)
            stages = await tx.list_cell_stages()
            await load_missing_records(known, {s.cell_id for s in stages}, tx.get_cell)
        executor = self._resolved_stage_executor(known)
        stageable = {cid: c for cid, c in known.items() if c.state in _STAGEABLE_CELL_STATES}
        by_cell: dict[str, list[rec.CellStageRecord]] = {}
        for stage in stages:
            by_cell.setdefault(stage.cell_id, []).append(stage)
        for cid, held in sorted(by_cell.items()):
            await self._discard_superseded_stages(cid, known.get(cid), held, outcome)
        for cid, assets in sorted(_desired_stages(stageable, workloads, leases).items()):
            cell = stageable[cid]
            for asset in sorted(assets):
                if outcome.exhausted():
                    outcome.capped = 1
                    logger.info(
                        "cell staging reached its %s action budget for this pass", _st.MAX_STAGE_ACTIONS_PER_PASS
                    )
                    return outcome.as_counts()
                with trace_span("eyvan.cell_stage", cell=cid, asset=asset):
                    await self._stage_one_asset(
                        cell, asset, executor=executor, policy=policy, now=moment, outcome=outcome
                    )
        return outcome.as_counts()

    async def _discard_superseded_stages(
        self,
        cell_id: str,
        cell: rec.CellRecord | None,
        stages: tp.Sequence[rec.CellStageRecord],
        outcome: _st.StageOutcome,
    ) -> None:
        for stage in stages:
            if cell is not None and stage.cell_generation == cell.generation:
                continue
            async with self.repository.transaction() as tx:
                cur = await tx.get_cell(cell_id)
                stored = await tx.get_cell_stage(cell_id, stage.asset)
                if stored is None or (cur is not None and stored.cell_generation >= cur.generation):
                    continue
                await tx.delete_cell_stage(cell_id, stored.asset)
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
        fn: tp.Callable[[_st.CellStageRequest], _st.CellStageMeasurement],
        request: _st.CellStageRequest,
        *,
        outcome: _st.StageOutcome,
        now: datetime,
        inconclusive_bytes: int,
        charge_attempt: bool,
        unsupported_level: int,
    ) -> _st.CellStageMeasurement | None:
        try:
            return await self._run_blocking(fn, request)
        except CellStageUnsupportedError as exc:
            logger.log(unsupported_level, "no staging executor for cell %s: %s", request.cell_id, exc)
        except _st.CellStageStaleError as exc:
            logger.info("%s %s on cell %s was fenced out: %s", verb, request.asset, request.cell_id, exc)
        except _st.CellStageRefusedError as exc:
            outcome.blocked += 1
            await self._record_stage(request, state=_SS.BLOCKED, reserved_bytes=0, detail=str(exc), now=now)
        except (_st.CellStageInconclusiveError, OSError) as exc:
            outcome.inconclusive += 1
            await self._record_stage(
                request,
                state=_SS.UNKNOWN,
                reserved_bytes=inconclusive_bytes,
                detail=str(exc),
                now=now,
                charge_attempt=charge_attempt,
            )
        return None

    async def _stage_one_asset(
        self,
        cell: rec.CellRecord,
        asset: str,
        *,
        executor: _st.CellStageExecutor,
        policy: CellStagePolicy,
        now: datetime,
        outcome: _st.StageOutcome,
    ) -> None:
        async with self.repository.transaction() as tx:
            loaded = await self._load_fenced_stage(tx, cell.id, asset, cell.generation)
            if loaded is None or loaded[0].state not in _STAGEABLE_CELL_STATES:
                return
            current, existing = loaded
            if existing is not None:
                if existing.state is _SS.STAGED:
                    await tx.put_cell_stage(existing.model_copy(update={"last_used_at": now}))
                    return
                if existing.state is _SS.BLOCKED:
                    return
                if existing.attempts >= policy.max_attempts:
                    await tx.put_cell_stage(
                        existing.model_copy(
                            update={
                                "state": _SS.BLOCKED,
                                "confirmed_at": None,
                                "detail": f"staging stopped after {existing.attempts} attempts; presence is unknown",
                                "updated_at": now,
                            }
                        )
                    )
                    outcome.blocked += 1
                    return
            headroom = _st.stage_headroom_bytes(
                await tx.list_cell_stages(cell_id=cell.id), cell=current, policy=policy, excluding=asset
            )
        if headroom <= 0:
            outcome.refused_by_budget += 1
            return

        req = self._stage_request(cell, asset, generation=cell.generation, max_bytes=headroom)
        outcome.actions += 1
        measured = await self._run_stage_rpc(
            "measuring",
            executor.measure,
            req,
            outcome=outcome,
            now=now,
            inconclusive_bytes=0,
            charge_attempt=True,
            unsupported_level=10,
        )
        if measured is None:
            return
        if measured.size_bytes > headroom:
            outcome.refused_by_budget += 1
            await self._record_stage(
                req,
                state=_SS.BLOCKED,
                reserved_bytes=0,
                detail=f"asset needs {measured.size_bytes} bytes; this cell may admit {headroom}",
                now=now,
            )
            return
        if await self._reserve_stage(req, measured=measured, policy=policy, now=now) is None:
            outcome.refused_by_budget += 1
            return
        outcome.actions += 1
        written = await self._run_stage_rpc(
            "staging",
            executor.stage,
            req,
            outcome=outcome,
            now=now,
            inconclusive_bytes=measured.size_bytes,
            charge_attempt=False,
            unsupported_level=20,
        )
        if written is not None:
            await self._confirm_stage(req, written=written, now=now, outcome=outcome)

    async def _reserve_stage(
        self,
        request: _st.CellStageRequest,
        *,
        measured: _st.CellStageMeasurement,
        policy: CellStagePolicy,
        now: datetime,
    ) -> rec.CellStageRecord | None:
        async with self.repository.transaction() as tx:
            if (
                loaded := await self._load_fenced_stage(tx, request.cell_id, request.asset, request.cell_generation)
            ) is None:
                return None
            cell, existing = loaded
            headroom = _st.stage_headroom_bytes(
                await tx.list_cell_stages(cell_id=request.cell_id), cell=cell, policy=policy, excluding=request.asset
            )
            res_bytes = max(measured.size_bytes, 0 if existing is None else existing.reserved_bytes)
            if res_bytes > headroom:
                return None
            reserved = _build_stage_record(
                request,
                existing,
                state=_SS.STAGING,
                reserved_bytes=res_bytes,
                attempts=(0 if existing is None else existing.attempts) + 1,
                now=now,
                digest=measured.digest,
                detail=None,
            )
            await tx.put_cell_stage(reserved)
            return reserved

    async def _confirm_stage(
        self,
        request: _st.CellStageRequest,
        *,
        written: _st.CellStageMeasurement,
        now: datetime,
        outcome: _st.StageOutcome,
    ) -> None:
        async with self.repository.transaction() as tx:
            loaded = await self._load_fenced_stage(
                tx, request.cell_id, request.asset, request.cell_generation, require_existing=True
            )
            if loaded is None:
                return
            _, existing = loaded
            assert existing is not None
            await tx.put_cell_stage(
                existing.model_copy(
                    update={
                        "state": _SS.STAGED,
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

    async def _restore_stage(self, stored: rec.CellStageRecord, *, now: datetime, operation: str) -> None:
        await self._with_owned_eviction(
            stored.cell_id,
            stored.asset,
            stored.cell_generation,
            operation,
            lambda tx, _c: tx.put_cell_stage(stored.model_copy(update={"updated_at": now})),
        )

    async def _record_stage(
        self,
        request: _st.CellStageRequest,
        *,
        state: rec.CellStageState,
        reserved_bytes: int,
        detail: str,
        now: datetime,
        charge_attempt: bool = False,
    ) -> None:
        policy = self._stage_policy()
        async with self.repository.transaction() as tx:
            if (
                loaded := await self._load_fenced_stage(tx, request.cell_id, request.asset, request.cell_generation)
            ) is None:
                return
            _, existing = loaded
            reserved_bytes = max(reserved_bytes, 0 if existing is None else existing.reserved_bytes)
            attempts = (0 if existing is None else existing.attempts) + int(charge_attempt)
            resolved = _SS.BLOCKED if state is _SS.UNKNOWN and attempts >= policy.max_attempts else state
            if resolved is _SS.BLOCKED and state is _SS.UNKNOWN:
                detail = f"{detail} (staging stopped after {attempts} attempts; presence is unknown)"
            await tx.put_cell_stage(
                _build_stage_record(
                    request,
                    existing,
                    state=resolved,
                    reserved_bytes=reserved_bytes,
                    attempts=attempts,
                    now=now,
                    digest=None if existing is None else existing.digest,
                    detail=detail[:2048],
                )
            )

    async def _evict_cell_stages_phase(self) -> tuple[_st.CellStageEvictionPlan, ...]:
        return await self.evict_cell_stages_once(dry_run=not self.settings.cell_stage_eviction_enabled)

    async def evict_cell_stages_once(
        self, *, dry_run: bool = True, now: datetime | None = None
    ) -> tuple[_st.CellStageEvictionPlan, ...]:
        policy = self._stage_policy()
        if not policy.enabled:
            return ()
        moment = now or rec.utcnow()
        async with self._read_session() as tx:
            if not (stages := await tx.list_cell_stages()):
                return ()
            cells = await tx.list_cells(states=_NON_DELETED_CELL_STATES)
            leases = await tx.list_leases(states=ACTIVE_LEASE_STATES)
            workloads = await tx.list_workloads(states=_LIVE_WORKLOAD_STATES)
        executor = self._resolved_stage_executor({c.id: c for c in cells})
        by_cell: dict[str, list[rec.CellStageRecord]] = {}
        for s in stages:
            by_cell.setdefault(s.cell_id, []).append(s)

        plans = []
        actions = 0
        for cell in sorted(cells, key=lambda c: c.id):
            if not (held := by_cell.get(cell.id)):
                continue
            plan = _st.plan_eviction(
                held,
                cell=cell,
                policy=policy,
                protected=_st.declared_assets_on_cell(cell.id, workloads, leases)
                | {s.asset for s in held if s.state is _SS.EVICTING},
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
            if actions >= _st.MAX_STAGE_ACTIONS_PER_PASS:
                logger.info("cell stage eviction reached its %s action budget", _st.MAX_STAGE_ACTIONS_PER_PASS)
                continue
            with trace_span("eyvan.cell_stage_eviction", cell=cell.id):
                actions += await self._execute_eviction(
                    cell, plan, executor=executor, now=moment, max_actions=_st.MAX_STAGE_ACTIONS_PER_PASS - actions
                )
        return tuple(plans)

    async def _execute_eviction(
        self,
        cell: rec.CellRecord,
        plan: _st.CellStageEvictionPlan,
        *,
        executor: _st.CellStageExecutor,
        now: datetime,
        max_actions: int = _st.MAX_STAGE_ACTIONS_PER_PASS,
    ) -> int:
        actions = 0
        for victim in plan.victims:
            if actions >= max_actions:
                break
            async with self.repository.transaction() as tx:
                loaded = await self._load_fenced_stage(
                    tx, cell.id, victim.asset, plan.cell_generation, require_existing=True
                )
                if loaded is None:
                    continue
                _, stored = loaded
                assert stored is not None
                protected = _st.declared_assets_on_cell(
                    cell.id,
                    await tx.list_workloads(states=_LIVE_WORKLOAD_STATES),
                    await tx.list_leases(states=ACTIVE_LEASE_STATES),
                )
                if victim.asset in protected:
                    logger.info("not evicting %s from cell %s: a running workload declared it", victim.asset, cell.id)
                    continue
                op = f"eviction:{uuid.uuid4().hex}"
                await tx.put_cell_stage(
                    stored.model_copy(
                        update={
                            "state": _SS.EVICTING,
                            "confirmed_at": None,
                            "detail": f"{op}: in progress",
                            "updated_at": now,
                        }
                    )
                )
            req = self._stage_request(
                cell, victim.asset, generation=plan.cell_generation, max_bytes=victim.reserved_bytes
            )
            actions += 1
            try:
                await self._run_blocking(executor.evict, req)
            except (CellStageUnsupportedError, _st.CellStageStaleError) as exc:
                logger.info("evicting %s from cell %s skipped (%s): %s", victim.asset, cell.id, type(exc).__name__, exc)
                await self._restore_stage(stored, now=now, operation=op)
                continue
            except (_st.CellStageInconclusiveError, OSError) as exc:
                logger.warning("eviction of %s from cell %s was inconclusive: %s", victim.asset, cell.id, exc)
                await self._with_owned_eviction(
                    cell.id,
                    victim.asset,
                    plan.cell_generation,
                    op,
                    lambda tx, cur, e=exc, o=op: tx.put_cell_stage(
                        cur.model_copy(
                            update={
                                "detail": f"{o}: eviction was inconclusive: {e}"[:2048],
                                "attempts": cur.attempts + 1,
                                "updated_at": now,
                            }
                        )
                    ),
                )
                continue
            await self._with_owned_eviction(
                cell.id,
                victim.asset,
                plan.cell_generation,
                op,
                lambda tx, _c, a=victim.asset: tx.delete_cell_stage(cell.id, a),
            )
        return actions


def _desired_stages(
    cells: tp.Mapping[str, rec.CellRecord],
    workloads: tp.Sequence[rec.WorkloadRecord],
    leases: tp.Sequence[rec.LeaseRecord],
) -> dict[str, set[str]]:
    wanted: dict[str, set[str]] = {}
    for cid in cells:
        for asset in _st.declared_assets_on_cell(cid, workloads, leases):
            if len(asset) > rec.MAX_CELL_STAGE_ASSET_LENGTH:
                logger.warning(
                    "not staging an asset on cell %s: its name is %s characters and a stage row keys on %s",
                    cid,
                    len(asset),
                    rec.MAX_CELL_STAGE_ASSET_LENGTH,
                )
                continue
            wanted.setdefault(cid, set()).add(asset)
    return wanted


__all__ = ("CellAgentStageExecutor", "CellStageUnsupportedError", "_ControllerStaging")
