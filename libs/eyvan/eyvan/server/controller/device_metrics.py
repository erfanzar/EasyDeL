# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Leader-only observations of exclusively assigned devices, off the scheduling path."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from urllib.parse import urlparse

from eyvan import records as rec
from eyvan.capacity.hardware_catalog import shape_for
from eyvan.server.controller._support import logger, run_bounded
from eyvan.server.service.device_history import MAX_DEVICES, MAX_FRAME_BYTES, DeviceFrame, frame_uri, scope_hash
from eyvan.server.service.scheduling import to_core_lease
from eyvan.worker.device_metrics import DeviceSample, DeviceScope


def _scopes(wl: rec.WorkloadRecord, lease: rec.LeaseRecord, cell: rec.CellRecord) -> list[DeviceScope]:
    """Use cell-local ranks; only select complete, known single-owner inventory."""
    # native-local can run several logical cells on the same host without device
    # isolation. A lease for all of a logical cell is not physical ownership.
    if cell.chip_sharing or lease.tpu_chips is not None or cell.executor != "eyvan-native":
        return []
    width = cell.runtime_process_count
    if width > MAX_DEVICES:
        return []
    resources = lease.resources.per_replica
    landed = to_core_lease(lease, wl, landed_worker_count=cell.worker_count).resources
    if resources.gpu and not resources.tpu:
        platform = "gpu"
        count, remainder = divmod(cell.capacity.gpu, width)
        if remainder or landed.get("gpu") != cell.capacity.gpu:
            return []
    elif resources.tpu and not resources.gpu:
        shape = shape_for(cell.accelerator_type or "")
        if not shape or shape.kind != "tpu" or not shape.chips_per_host or not shape.hosts:
            return []
        if shape.hosts * cell.worker_count != width:
            return []
        platform = "tpu"
        count = shape.chips_per_host
    elif not cell.capacity.gpu and not cell.capacity.tpu and resources.cpu > 0:
        platform = "cpu"
        count = int(cell.capacity.cpu) // width
        if width * count != cell.capacity.cpu or landed.get("cpu") != cell.capacity.cpu:
            return []
    else:
        return []
    if not 0 < width * count <= MAX_DEVICES:
        return []
    return [
        DeviceScope(
            cell_id=cell.id,
            host_id=f"rank:{rank}",
            platform=platform,
            device_id=str(device),
            lease_id=lease.id,
            workload_id=wl.id,
            workload_generation=wl.generation,
        )
        for rank in range(width)
        for device in range(count)
    ]


class _ControllerDeviceMetrics:
    @staticmethod
    def _device_dispatch(
        wl: rec.WorkloadRecord,
        topology: rec.WorkloadAttemptTopology,
        pairs: Sequence[tuple[rec.LeaseRecord, rec.CellRecord]],
    ) -> tuple[rec.WorkloadAttemptTopology, dict[str, list[DeviceScope]]]:
        """Freeze an optional inventory. Ambiguous placement must not block dispatch or create false readings."""
        if topology.total_rank_count > MAX_DEVICES:
            return topology, {}
        inventory = {}
        hosts: set[str] = set()
        members = {cell.id: (lease, cell) for lease, cell in pairs}
        try:
            for frozen in topology.cells:
                lease, cell = members[frozen.cell_id]
                scopes = _scopes(wl, lease, cell)
                if not scopes or frozen.runtime_process_count != cell.runtime_process_count:
                    return topology, {}
                # The agent, not the plane, knows which physical offsets the GPU runtime
                # selected on a shared host. Do not assign zero-based device IDs twice.
                if topology.total_rank_count > 1 and not frozen.worker_endpoints and scopes[0].platform != "tpu":
                    return topology, {}
                for endpoint in frozen.worker_endpoints:
                    host = urlparse(endpoint).hostname
                    if not host or host in hosts:
                        return topology, {}
                    hosts.add(host)
                inventory[cell.id] = scopes
        except ValueError:
            return topology, {}
        fingerprints = tuple(scope_hash(scope) for group in inventory.values() for scope in group)
        if len(fingerprints) > MAX_DEVICES:
            return topology, {}
        return topology.model_copy(update={"device_scope_hashes": fingerprints}), inventory

    async def collect_device_metrics_once(self) -> int:
        if not self.settings.device_metrics_interval_s or self.service.artifact_store is None:
            return 0
        async with self._read_session() as tx:
            active = await tx.list_workloads(states=frozenset({rec.WorkloadState.RUNNING}))

        async def collect(wl: rec.WorkloadRecord) -> bool:
            try:
                return await self._collect_devices(wl)
            except Exception as exc:
                # Neither a probe failure nor a full artifact quota may fail or reschedule a job.
                logger.warning("device observation unavailable for %s (%s)", wl.id, type(exc).__name__)
                return False

        return sum(await run_bounded(active, collect, concurrency=min(8, self.settings.log_archive_concurrency)))

    async def _collect_devices(self, wl: rec.WorkloadRecord) -> bool:
        if not wl.remote_id or wl.remote_id != f"{wl.id}-a{wl.attempt}-g{wl.generation}" or not wl.lease_id:
            return False
        now = rec.utcnow()
        uri = frame_uri(wl.id, wl.attempt, now)
        async with self._read_session() as tx:
            topology = await tx.get_workload_topology(wl.id, wl.attempt)
            if not topology or topology.generation != wl.generation or topology.total_rank_count > MAX_DEVICES:
                return False
            if await tx.get_managed_artifact(wl.org_id, wl.project_id, uri) is not None:
                return False
            leases = await self.service._current_leases(tx, wl)
            pairs = []
            for lease in leases:
                cell = await tx.get_cell(lease.cell_id)
                if (
                    cell is None
                    or lease.state != rec.LeaseState.ACTIVE
                    or lease.revocation_reason
                    or lease.settled_at is not None
                    or lease.expires_at <= now
                    or lease.generation != wl.generation
                    or lease.cell_generation != cell.generation
                ):
                    return False
                pairs.append((lease, cell))
        frozen = self._freeze_attempt_topology(wl, [cell for _, cell in pairs])
        frozen, inventory = self._device_dispatch(wl, frozen, pairs)
        if not inventory or frozen.digest != topology.digest:
            return False
        if frozen.device_scope_hashes != topology.device_scope_hashes:
            return False
        targets = [(lease, cell, inventory[cell.id]) for lease, cell in pairs]
        samples = []
        for lease, cell, scopes in targets:
            rows = await self._run_blocking(self._agent_factory(cell).device_metrics, cell.id, wl.remote_id, scopes)
            expected = set(scopes)
            for row in rows:
                if not isinstance(row, DeviceSample):
                    return False
                scope = DeviceScope.model_validate(row.model_dump(include=set(DeviceScope.model_fields)))
                since = max(topology.frozen_at, lease.run_started_at or lease.created_at)
                if scope not in expected or row.sampled_at < since:
                    return False
                expected.remove(scope)
                samples.append(row)
        observed = rec.utcnow()
        if not samples or any(not timedelta() <= observed - row.sampled_at <= timedelta(seconds=30) for row in samples):
            return False
        # No worker or blob I/O under the lease lock. Recheck all members, not just the leader.
        async with self._read_session() as tx:
            for lease, cell, scopes in targets:
                pair = await self._verify_observed_ownership(
                    tx, wl, lease, cell.id, frozenset({rec.WorkloadState.RUNNING}), frozenset({rec.LeaseState.ACTIVE})
                )
                if not pair or pair[0].expires_at <= observed or pair[0].settled_at or pair[0].revocation_reason:
                    return False
                if _scopes(wl, *pair) != scopes:
                    return False
                if self._cell_worker_endpoints(pair[1]) != self._cell_worker_endpoints(cell):
                    return False
        frame = DeviceFrame(
            attempt=wl.attempt,
            topology_digest=topology.digest,
            expected=sum(len(t[2]) for t in targets),
            observed_at=observed,
            samples=samples,
        )
        payload = frame.model_dump_json().encode()
        if len(payload) > MAX_FRAME_BYTES:
            return False
        await self.service.upload_managed_artifact(
            org_id=wl.org_id, project_id=wl.project_id, uri=uri, payload=payload, actor="system:device-observer"
        )
        return True
