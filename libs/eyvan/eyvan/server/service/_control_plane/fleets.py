# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from eyvan._internal import fleet_init_script
from eyvan.capacity.automatic import overlaps_automatic_quota
from eyvan.domain.models import ResourceVector
from eyvan.records import ResourceLimits
from eyvan.server.service._control_plane import shared as s
from eyvan.server.service.reservation_calendar import holds_cell
from eyvan.server.service.scheduling import automatic, to_core_lease

_TERMINAL_LEASE_STATES = frozenset({s.LeaseState.RELEASED, s.LeaseState.EXPIRED})
_DISCARDABLE_OUTBOX_STATES = frozenset({s.OutboxState.PENDING, s.OutboxState.PROCESSING, s.OutboxState.FAILED})


def _fleet_pool_declaration(pool: s.rec.CapacityPoolRecord) -> s.JsonObject:
    return {**s._pool_declaration(pool), "demand_below_supply_since": None}


def _require_manual_pool(pool: s.rec.CapacityPoolRecord, previous: s.rec.CapacityPoolRecord | None = None) -> None:
    if automatic(pool) or (previous is not None and automatic(previous)):
        raise s.ConflictError("automatic capacity pools may only be disabled by an operator")


def init_script_unsupported_reason(pool: s.rec.CapacityPoolRecord) -> str | None:
    """Return why a pool's new cells would never run a fleet init script, or ``None``."""
    if pool.provider != "gcp":
        return f"pool {pool.id!r} uses provider {pool.provider!r}, whose hosts do not run fleet init scripts"
    if (pool.capacity_backend or "").strip().lower() == "gcp-attach":
        return (
            f"pool {pool.id!r} is an attached TPU: Eyvan never creates its hosts, so a script here would never run; "
            "pass setup to `eyvan gcp connect --init-command` instead"
        )
    return None


def _carry_init_script(
    pool: s.rec.CapacityPoolRecord, prev: s.rec.CapacityPoolRecord | None
) -> s.rec.CapacityPoolRecord:
    if prev is None or any(fleet_init_script.is_entry(i) for i in pool.runtime.init_commands):
        return pool
    if (script := fleet_init_script.extract(prev.runtime.init_commands)) is None:
        return pool
    cmds = fleet_init_script.with_script(pool.runtime.init_commands, script)
    return pool.model_copy(update={"runtime": pool.runtime.model_copy(update={"init_commands": cmds})})


def _disabled_pool(pool: s.rec.CapacityPoolRecord, now: s.datetime) -> s.rec.CapacityPoolRecord:
    upd = {
        "enabled": False,
        "min_cells": 0,
        "max_cells": 0,
        "initial_cells": 0,
        "generation": pool.generation + 1,
        "updated_at": now,
    }
    return pool.model_copy(update=upd)


async def _require_fleet_pools(tx, fleet_name: str) -> list[s.rec.CapacityPoolRecord]:
    if not (pools := await tx.list_capacity_pools(fleet_name=fleet_name)):
        raise s.NotFoundError(f"fleet {fleet_name!r} was not found")
    return pools


async def _manual_declaration_members(
    tx: s.RepositorySession, fleet_name: str, supplied: s.tp.Sequence[s.rec.CapacityPoolRecord]
) -> list[s.rec.CapacityPoolRecord]:
    # Quota ownership is global, even when the automatic policy is no longer configured.
    pools = await tx.list_capacity_pools()
    for existing in pools:
        if automatic(existing) and any(overlaps_automatic_quota(existing, pool) for pool in supplied):
            raise s.ConflictError("capacity quota conflicts with automatic capacity")
    return [pool for pool in pools if pool.fleet_name == fleet_name]


async def _lock_fleet_pools(
    tx: s.RepositorySession, fleet_name: str, supplied: s.tp.Sequence[s.rec.CapacityPoolRecord] = ()
) -> dict[str, s.rec.CapacityPoolRecord]:
    # Listing doesn't lock. Serialize even omitted pools with booking, and use
    # the current declarations rather than overwriting a concurrent change.
    members = (
        await _manual_declaration_members(tx, fleet_name, supplied)
        if supplied
        else await tx.list_capacity_pools(fleet_name=fleet_name)
    )
    ids = {p.id for p in members}
    ids.update(p.id for p in supplied)
    existing = {}
    for pid in sorted(ids):
        pool = await tx.get_capacity_pool(pid)
        if pool is not None:
            if pool.fleet_name != fleet_name:
                raise s.ConflictError(f"capacity pool {pid!r} already belongs to fleet {pool.fleet_name!r}")
            existing[pid] = pool
    if not existing and not supplied:
        raise s.NotFoundError(f"fleet {fleet_name!r} was not found")
    return existing


async def _require_pool_unreserved(tx: s.RepositorySession, pool_id: str) -> None:
    rows = await tx.list_cell_reservations(pool_id=pool_id)
    now = s.utcnow()
    if any(holds_cell(row, now) for row in rows):
        raise s.ConflictError(f"capacity pool {pool_id!r} has reserved cells")


async def _check_cell_fences(tx, cell: s.CellRecord, exp_cell_gen: int | None, exp_pool_gen: int | None) -> None:
    if exp_cell_gen is not None and cell.generation != exp_cell_gen:
        raise s.ConflictError("cell generation changed before capacity mutation")
    if exp_pool_gen is not None:
        pool = await tx.get_capacity_pool(cell.pool_id) if cell.pool_id else None
        if pool is None or pool.generation != exp_pool_gen:
            raise s.ConflictError("capacity pool changed before autoscale mutation")


class FleetsMixin:
    """Transactional fleets operations."""

    @staticmethod
    async def _lock_capacity_declaration(
        tx: s.RepositorySession, fleet_name: str | None = None, pool_ids: s.tp.Iterable[str] = ()
    ) -> None:
        # Two first inserts can share quota without sharing a fleet or pool ID.
        # Always lock global membership before fleet, sorted pool IDs, then rows.
        await tx.get_idempotency("fleet", "capacity.declaration", "global")
        if fleet_name is not None:
            await tx.get_idempotency("fleet", "fleet.identifier", fleet_name)
        for pid in sorted(set(pool_ids)):
            await tx.get_idempotency("fleet", "capacity_pool.identifier", pid)

    @staticmethod
    async def _require_cell_empty(tx, cell_id: str) -> None:
        if active := [
            ls for ls in await tx.list_leases() if ls.cell_id == cell_id and ls.state not in _TERMINAL_LEASE_STATES
        ]:
            raise s.ConflictError(f"cell {cell_id!r} still owns {len(active)} active lease(s)")

    async def _finish_fleet_op(
        self, tx, principal, op, key, fp, rtype, rid, action=None, payload=None, *, states=None
    ) -> None:
        await self._record_idempotency(tx, "fleet", op, key, fp, rtype, rid)
        if action is not None:
            await self._audit_scoped(tx, principal, rtype, rid, action, payload, states=states)

    async def upsert_capacity_pool(
        self, principal: s.Principal, pool: s.rec.CapacityPoolRecord, *, idempotency_key: str
    ) -> tuple[s.rec.CapacityPoolRecord, bool]:
        """Create or update one declarative autoscaling node type."""
        norm = pool.model_copy(update={"generation": 1, "created_at": s.datetime.min, "updated_at": s.datetime.min})
        key, fp = self._idemp_key_fp(idempotency_key, norm)
        async with self.repository.transaction() as tx:
            replayed = await self._replay_or_none(
                tx, "fleet", "capacity-pool.upsert", key, fp, tx.get_capacity_pool, "capacity pool"
            )
            if replayed is None:
                await self._lock_capacity_declaration(tx, pool.fleet_name, (pool.id,))
            existing = await tx.get_capacity_pool(pool.id)
            self._require_capacity_administration(
                principal,
                declared_owner=pool.owner_org_id,
                existing_owner=None if existing is None else existing.owner_org_id,
            )
            if existing is not None and pool.owner_org_id != existing.owner_org_id:
                self._auth(principal, s.Permission.MANAGE_FLEET)
            if replayed is not None:
                return replayed, True
            _require_manual_pool(pool, existing)
            members = await _manual_declaration_members(tx, pool.fleet_name, (pool,))
            for member in members:
                _require_manual_pool(member)
            if existing is not None:
                await _require_pool_unreserved(tx, pool.id)
            if group := pool.quota_group:
                peers = [p for p in members if p.quota_group == group and p.id != pool.id]
                try:
                    s.rec.validate_capacity_pool_quota_groups([*peers, pool])
                except ValueError as exc:
                    raise s.InputError(str(exc)) from exc
            now = s.utcnow()
            upd = {
                "generation": 1 if existing is None else existing.generation + 1,
                "created_at": now if existing is None else existing.created_at,
                "updated_at": now,
            }
            stored = pool.model_copy(update=upd)
            await tx.put_capacity_pool(stored)
            ev = {"fleet_name": stored.fleet_name, "node_type": stored.node_type, "generation": stored.generation}
            act = "capacity_pool.created" if existing is None else "capacity_pool.updated"
            await self._finish_fleet_op(
                tx, principal, "capacity-pool.upsert", key, fp, "capacity_pool", stored.id, act, ev
            )
            return stored, False

    async def apply_fleet(
        self,
        principal: s.Principal,
        fleet_name: str,
        pools: s.tp.Sequence[s.rec.CapacityPoolRecord],
        *,
        idempotency_key: str,
    ) -> tuple[list[s.rec.CapacityPoolRecord], bool]:
        """Atomically apply every node type in one declarative fleet (fleet admins only)."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        if not fleet_name or fleet_name != fleet_name.strip():
            raise s.InputError("fleet name must be non-empty and trimmed")
        if not pools:
            raise s.InputError("fleet configuration must contain at least one capacity pool")
        if any(p.fleet_name != fleet_name for p in pools):
            raise s.InputError("capacity pool fleet_name must match the fleet URL")
        if len({p.id for p in pools}) != len(pools):
            raise s.InputError("fleet configuration contains duplicate capacity pool IDs")
        try:
            s.rec.validate_capacity_pool_quota_groups(pools)
        except ValueError as exc:
            raise s.InputError(str(exc)) from exc
        normalized = [{**_fleet_pool_declaration(p), "enabled": p.enabled} for p in sorted(pools, key=lambda p: p.id)]
        key, fp = self._idemp_key_fp(idempotency_key, {"fleet_name": fleet_name, "pools": normalized})
        async with self.repository.transaction() as tx:
            if await self._idempotent_resource(tx, "fleet", "fleet.apply", key, fp) is not None:
                return await tx.list_capacity_pools(fleet_name=fleet_name), True
            supplied_ids = {p.id for p in pools}
            await self._lock_capacity_declaration(tx, fleet_name, supplied_ids)
            existing = await _lock_fleet_pools(tx, fleet_name, pools)
            # Omission disables a pool in a manual apply. Protect even disabled
            # automatic members before writing any part of the declaration.
            for member in existing.values():
                _require_manual_pool(member)
            now = s.utcnow()
            for pool in (_carry_init_script(p, existing.get(p.id)) for p in pools):
                prev = existing.get(pool.id)
                _require_manual_pool(pool)
                if prev is not None and prev.enabled and _fleet_pool_declaration(prev) == _fleet_pool_declaration(pool):
                    continue
                if prev is not None:
                    await _require_pool_unreserved(tx, pool.id)
                if (
                    prev is not None
                    and prev.enabled
                    and prev.chip_sharing != pool.chip_sharing
                    and _fleet_pool_declaration(prev.model_copy(update={"chip_sharing": pool.chip_sharing}))
                    == _fleet_pool_declaration(pool)
                ):
                    share_upd = {"chip_sharing": pool.chip_sharing, "updated_at": now}
                    await tx.put_capacity_pool(prev.model_copy(update=share_upd))
                    for cell in await tx.list_cells():
                        if cell.pool_id == pool.id and cell.state is not s.CellState.DELETED:
                            await tx.put_cell(cell.model_copy(update=share_upd))
                    continue
                upd = {
                    "enabled": True,
                    "initialized_at": None,
                    "generation": 1 if prev is None else prev.generation + 1,
                    "created_at": now if prev is None else prev.created_at,
                    "updated_at": now,
                }
                await tx.put_capacity_pool(pool.model_copy(update=upd))
            for pool_id, prev in existing.items():
                if pool_id not in supplied_ids and prev.enabled:
                    await _require_pool_unreserved(tx, pool_id)
                    await tx.put_capacity_pool(_disabled_pool(prev, now))
            ev = {"capacity_pools": sorted(supplied_ids)}
            await self._finish_fleet_op(tx, principal, "fleet.apply", key, fp, "fleet", fleet_name, "fleet.applied", ev)
            return await tx.list_capacity_pools(fleet_name=fleet_name), False

    async def get_fleet_init_script(self, principal: s.Principal, fleet_name: str) -> s.JsonObject:
        """Return a fleet's dashboard-managed init script and support status."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self._read_session() as tx:
            pools = await _require_fleet_pools(tx, fleet_name)
        scripts = {fleet_init_script.extract(p.runtime.init_commands) for p in pools}
        unsupported = [r for p in pools if (r := init_script_unsupported_reason(p))]
        script = next((item for item in sorted(scripts, key=lambda x: x or "") if item), None)
        others = sorted({c for p in pools for c in p.runtime.init_commands if not fleet_init_script.is_entry(c)})
        return {
            "fleet": fleet_name,
            "script": script or "",
            "consistent": len(scripts) == 1,
            "supported": not unsupported,
            "unsupported_reasons": unsupported,
            "other_init_commands": others,
            "pools": [p.id for p in pools],
            "max_bytes": fleet_init_script.MAX_SCRIPT_BYTES,
        }

    async def set_fleet_init_script(
        self, principal: s.Principal, fleet_name: str, script: str, *, idempotency_key: str
    ) -> tuple[s.JsonObject, bool]:
        """Replace or remove the init script on every pool of a fleet."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        try:
            normalized = fleet_init_script.normalize(script)
        except fleet_init_script.InitScriptError as exc:
            raise s.InputError(str(exc)) from exc
        key, fp = self._idemp_key_fp(idempotency_key, {"fleet_name": fleet_name, "script": normalized})
        async with self.repository.transaction() as tx:
            existing_key = await self._idempotent_resource(tx, "fleet", "fleet.init_script", key, fp)
            replayed = existing_key is not None
            if not replayed:
                pools = (await _lock_fleet_pools(tx, fleet_name)).values()
                if normalized and (unsupported := [r for p in pools if (r := init_script_unsupported_reason(p))]):
                    raise s.InputError("; ".join(unsupported))
                now = s.utcnow()
                changed = []
                for pool in pools:
                    commands = fleet_init_script.with_script(pool.runtime.init_commands, normalized or None)
                    if commands == pool.runtime.init_commands:
                        continue
                    _require_manual_pool(pool)
                    await _require_pool_unreserved(tx, pool.id)
                    try:
                        upd = {
                            "runtime": pool.runtime.model_copy(update={"init_commands": commands}),
                            "generation": pool.generation + 1,
                            "initialized_at": None,
                            "updated_at": now,
                        }
                        stored = s.rec.CapacityPoolRecord.model_validate(pool.model_copy(update=upd).model_dump())
                    except ValueError as exc:
                        raise s.InputError(f"pool {pool.id!r} rejects this init script: {exc}") from exc
                    await tx.put_capacity_pool(stored)
                    changed.append(pool.id)
                act = "fleet.init_script_set" if normalized else "fleet.init_script_removed"
                ev = {
                    "capacity_pools": changed,
                    "sha256_16": fleet_init_script.digest(normalized),
                    "bytes": len(normalized.encode("utf-8")),
                }
                await self._finish_fleet_op(tx, principal, "fleet.init_script", key, fp, "fleet", fleet_name, act, ev)
        return await self.get_fleet_init_script(principal, fleet_name), replayed

    async def list_submit_fleets(self, principal: s.Principal, *, org_id: str, project_id: str) -> list[str]:
        """Return sorted runnable fleet names without exposing pool topology."""
        pools = await self.list_capacity(principal, org_id=org_id, project_id=project_id)
        return sorted({p.fleet_name for p in pools})

    async def list_capacity_pools(
        self, principal: s.Principal, *, fleet_name: str | None = None
    ) -> list[s.rec.CapacityPoolRecord]:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self._read_session() as tx:
            return await tx.list_capacity_pools(fleet_name=fleet_name)

    async def get_capacity_pool(self, principal: s.Principal, *, pool_id: str) -> s.rec.CapacityPoolRecord:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self._read_session() as tx:
            return s.require_record(await tx.get_capacity_pool(pool_id), "capacity pool", pool_id)

    async def list_capacity(
        self,
        principal: s.Principal,
        *,
        org_id: str,
        project_id: str,
        accelerator_type: str | None = None,
        capacity_class: s.rec.CapacityClass | None = None,
        legacy_only: bool = False,
    ) -> list[s.rec.CapacityPoolRecord]:
        """Return enabled pools a caller may submit to, optionally filtered by shape."""
        self._auth(principal, s.Permission.SUBMIT, org_id, project_id)
        async with self._read_session() as tx:
            pools = await self._visible_capacity(tx, principal, org_id, project_id)
        return [
            p
            for p in pools
            if p.enabled
            and p.max_cells > 0
            and (not legacy_only or not automatic(p))
            and (accelerator_type is None or p.accelerator_type == accelerator_type)
            and (capacity_class is None or p.capacity_class == capacity_class)
        ]

    async def disable_capacity_pool(
        self, principal: s.Principal, pool_id: str, *, idempotency_key: str
    ) -> tuple[s.rec.CapacityPoolRecord, bool]:
        """Disable a pool so its managed cells drain to zero."""
        key, fp = self._idemp_key_fp(idempotency_key, {"pool_id": pool_id, "enabled": False})
        async with self.repository.transaction() as tx:
            existing_key = await self._idempotent_resource(tx, "fleet", "capacity-pool.disable", key, fp)
            pool = s.require_record(await tx.get_capacity_pool(pool_id), "capacity pool", pool_id)
            self._require_capacity_administration(
                principal, declared_owner=pool.owner_org_id, existing_owner=pool.owner_org_id
            )
            if existing_key is not None:
                return pool, True
            await _require_pool_unreserved(tx, pool_id)
            stored = _disabled_pool(pool, s.utcnow())
            await tx.put_capacity_pool(stored)
            ev = {"fleet_name": stored.fleet_name, "node_type": stored.node_type}
            await self._finish_fleet_op(
                tx, principal, "capacity-pool.disable", key, fp, "capacity_pool", stored.id, "capacity_pool.disabled", ev
            )
            return stored, False

    async def disable_fleet(
        self, principal: s.Principal, fleet_name: str, *, idempotency_key: str
    ) -> tuple[list[s.rec.CapacityPoolRecord], bool]:
        """Disable every pool in a fleet so the autoscaler drains it to zero."""
        self._auth(principal, s.Permission.MANAGE_FLEET)
        key, fp = self._idemp_key_fp(idempotency_key, {"fleet_name": fleet_name, "enabled": False})
        async with self.repository.transaction() as tx:
            existing_key = await self._idempotent_resource(tx, "fleet", "fleet.disable", key, fp)
            if existing_key is not None:
                return await _require_fleet_pools(tx, fleet_name), True
            pools = (await _lock_fleet_pools(tx, fleet_name)).values()
            now = s.utcnow()
            for pool in pools:
                if pool.enabled or pool.max_cells != 0:
                    await _require_pool_unreserved(tx, pool.id)
                    await tx.put_capacity_pool(_disabled_pool(pool, now))
            await self._finish_fleet_op(tx, principal, "fleet.disable", key, fp, "fleet", fleet_name, "fleet.disabled")
            return await tx.list_capacity_pools(fleet_name=fleet_name), False

    @staticmethod
    async def _annotate_cell_occupancy(tx: s.RepositorySession, cells: list[s.CellRecord]) -> list[s.CellRecord]:
        by_cell: dict[str, list[s.LeaseRecord]] = {}
        for ls in await tx.list_leases(states=s.ACTIVE_LEASE_STATES):
            by_cell.setdefault(ls.cell_id, []).append(ls)
        jobs: dict[str, s.WorkloadRecord | None] = {}
        annotated = []
        for cell in cells:
            held = by_cell.get(cell.id, ())
            total = ResourceVector()
            allocated = None
            for ls in held:
                if ls.cell_generation != cell.generation:
                    break
                gang = ls.resources
                # With a single worker, or a gang already filling the entire
                # slice, no additional worker multiplier can apply.
                if cell.worker_count == 1 or gang.per_replica.tpu * gang.replicas == cell.allocatable.tpu > 0:
                    total += ResourceVector(s.resource_quantities(gang.per_replica)).scale(gang.replicas)
                    continue
                if ls.workload_id not in jobs:
                    jobs[ls.workload_id] = await tx.get_workload(ls.workload_id)
                job = jobs[ls.workload_id]
                if job is None or (job.org_id, job.project_id) != (ls.org_id, ls.project_id):
                    break  # Unknown worker scope: don't claim the remainder is idle.
                total += to_core_lease(ls, job, landed_worker_count=cell.worker_count).resources
            else:
                quantities = total.as_dict()
                allocated = ResourceLimits(
                    cpu=float(quantities.pop("cpu", 0)),
                    memory_gib=float(quantities.pop("memory_gib", 0)),
                    tpu=int(quantities.pop("tpu", 0)),
                    gpu=int(quantities.pop("gpu", 0)),
                    custom={name: float(qty) for name, qty in quantities.items()},
                )
            upd = {
                "allocated": allocated,
                "active_workloads": len({ls.workload_id for ls in held}),
                "active_projects": tuple(sorted({f"{ls.org_id}/{ls.project_id}" for ls in held})),
            }
            annotated.append(cell.model_copy(update=upd))
        return annotated

    async def list_cells(self, principal: s.Principal) -> list[s.CellRecord]:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self._read_session() as tx:
            return await self._annotate_cell_occupancy(tx, await tx.list_cells())

    async def get_cell(self, principal: s.Principal, cell_id: str) -> s.CellRecord:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        async with self._read_session() as tx:
            cell = s.require_record(await tx.get_cell(cell_id), "cell", cell_id)
            return (await self._annotate_cell_occupancy(tx, [cell]))[0]

    async def drain_cell(
        self, principal: s.Principal, cell_id: str, *, idempotency_key: str, **opts: s.tp.Any
    ) -> tuple[s.CellRecord, bool]:
        """Stop new placement and ask the cell agent to drain capacity."""
        return await self._change_cell_state(
            principal, cell_id, s.CellState.DRAINING, "capacity.drain", "cell.drain", idempotency_key, **opts
        )

    async def delete_cell(
        self, principal: s.Principal, cell_id: str, *, idempotency_key: str, force: bool = False, **opts: s.tp.Any
    ) -> tuple[s.CellRecord, bool]:
        """Release provider capacity after every lease has left the cell (or force-delete)."""
        target, op = (s.CellState.DELETED, "cell.force_delete") if force else (s.CellState.DELETING, "cell.delete")
        return await self._change_cell_state(
            principal,
            cell_id,
            target,
            "capacity.release",
            op,
            idempotency_key,
            require_empty=True,
            bump_generation=True,
            force=force,
            **opts,
        )

    async def _change_cell_state(
        self,
        principal,
        cell_id: str,
        target: s.CellState,
        topic: str,
        operation: str,
        idempotency_key: str,
        *,
        require_empty: bool = False,
        bump_generation: bool = False,
        force: bool = False,
        expected_workload=None,
        expected_cell_generation=None,
        expected_pool_generation=None,
    ) -> tuple[s.CellRecord, bool]:
        self._auth(principal, s.Permission.MANAGE_FLEET)
        decl: s.JsonObject = {
            "cell_id": cell_id,
            "target": target.value,
            **({"force": True} if force else {}),
            **(
                {"expected_workload": expected_workload.model_dump(mode="json")} if expected_workload is not None else {}
            ),
            **({"expected_cell_generation": expected_cell_generation} if expected_cell_generation is not None else {}),
            **({"expected_pool_generation": expected_pool_generation} if expected_pool_generation is not None else {}),
            **({"require_empty": True} if require_empty and operation == "cell.drain" else {}),
        }
        key, fp = self._idemp_key_fp(idempotency_key, decl)
        async with self.repository.transaction() as tx:
            existing_key = await self._idempotent_resource(tx, "fleet", operation, key, fp)
            if expected_workload is not None:
                cur_wl = await tx.get_workload(expected_workload.id)
                if cur_wl is None or any(
                    getattr(cur_wl, f) != getattr(expected_workload, f)
                    for f in ("generation", "state", "lease_id", "lease_ids", "remote_id")
                ):
                    raise s.ConflictError("execution ownership changed before cell drain")
            cell = s.require_record(await tx.get_cell(cell_id), "cell", cell_id)
            if force and existing_key is not None:
                return cell, True
            await _check_cell_fences(tx, cell, expected_cell_generation, expected_pool_generation)
            if expected_workload is not None:
                owned = False
                for lid in self._workload_lease_ids(expected_workload):
                    ls = await tx.get_lease(lid)
                    if (
                        ls is not None
                        and ls.cell_id == cell_id
                        and ls.workload_id == expected_workload.id
                        and ls.state not in _TERMINAL_LEASE_STATES
                    ):
                        owned = True
                        break
                if not owned or cell.state is not s.CellState.READY:
                    raise s.ConflictError("execution no longer owns ready capacity")
            if existing_key is not None:
                return cell, True
            if not force and cell.state in {s.CellState.DELETING, s.CellState.DELETED}:
                if target is s.CellState.DRAINING:
                    raise s.ConflictError(f"cannot drain a {cell.state.value} cell")
                # Another client may retry with a fresh key. Do not rotate the
                # fence of an outstanding release: the agent needs that exact
                # generation to settle a create whose reply was lost.
                releases = await tx.list_outbox_for_aggregates(
                    "cell", {cell.id: cell.generation}, topic="capacity.release"
                )
                if cell.state is s.CellState.DELETED or any(c.state in _DISCARDABLE_OUTBOX_STATES for c in releases):
                    await self._finish_fleet_op(tx, principal, operation, key, fp, "cell", cell.id)
                    return cell, False
            await self._require_cell_unreserved(tx, cell_id)
            if require_empty:
                await self._require_cell_empty(tx, cell_id)
            now = s.utcnow()
            if force:
                cmds = await tx.list_outbox_for_aggregates("cell", {cell.id: cell.generation})
                await self._discard_outbox(
                    tx, [c for c in cmds if c.state in _DISCARDABLE_OUTBOX_STATES], "force-deleted by operator", now
                )
                if cell.state is s.CellState.DELETED:
                    stored = cell
                    action = None
                else:
                    upd = {
                        "state": s.CellState.DELETED,
                        "generation": cell.generation + 1,
                        "unavailable_reason": None,
                        "unavailable_detail": None,
                        "updated_at": now,
                    }
                    stored = cell.model_copy(update=upd)
                    action = "cell.force_deleted"
                    await tx.put_cell(stored)
            else:
                stored = cell.model_copy(
                    update={
                        "state": target,
                        "generation": cell.generation + int(bump_generation),
                        # Only release the request when its apply can no longer run.
                        "autoscale_request_workload_id": None,
                        "updated_at": now,
                    }
                )
                await tx.put_cell(stored)
                okey = f"{operation}:{stored.id}:{stored.generation}"
                await self._outbox(tx, topic, "cell", stored.id, okey, stored.generation, {"cell_id": stored.id})
                action = topic
            await self._finish_fleet_op(
                tx, principal, operation, key, fp, "cell", stored.id, action, states=(cell.state.value, target.value)
            )
            return stored, False
