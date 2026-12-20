# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Rendering and dispatching workload, gang, cancel, and checkpoint commands."""

from __future__ import annotations

import asyncio
import base64
import functools
import hashlib
import json
import shlex
import typing as tp
import uuid
from dataclasses import dataclass
from datetime import timedelta
from urllib.parse import urlencode, urlparse

from pydantic import ValidationError

from eyvan import records as rec
from eyvan._internal import build_identity as _build_identity_mod
from eyvan._internal.plane_tls import CONTROL_PLANE_CA_B64_ENV, control_plane_ca_b64
from eyvan.capacity import READY_CAPACITY_STATUSES
from eyvan.records import CrossRegionTransferPolicy, LeaseState, WorkloadState, utcnow
from eyvan.secrets import redact_secret_material
from eyvan.server.controller._support import StaleOutboxCommand, run_bounded
from eyvan.server.service.errors import ConflictError, InputError
from eyvan.server.service.state import ACTIVE_LEASE_STATES, TERMINAL_WORKLOAD_STATES
from eyvan.storage import _region_guard as _rg
from eyvan.storage._gcp import default_gcp_token_provider
from eyvan.storage._region_guard import resolve_bucket_location
from eyvan.track._store import join_uri
from eyvan.worker.agent import models as _am
from eyvan.worker.agent.client import CellAgentInvalidConfigurationError
from eyvan.worker.device_probe import DEVICE_SCOPES_KEY
from eyvan.worker.distributed_environment import NATIVE_RENDEZVOUS_PORTS, chip_submission_id, tpu_chip_environment

if tp.TYPE_CHECKING:
    from eyvan.server.persistence import RepositorySession

    _Tx: tp.TypeAlias = RepositorySession

_T = tp.TypeVar("_T")
_CS = rec.CellState
_LS = LeaseState
_WS = WorkloadState
_OS = rec.OutboxState
_CRP = CrossRegionTransferPolicy
_WL: tp.TypeAlias = rec.WorkloadRecord
_Lease: tp.TypeAlias = rec.LeaseRecord
_Cell: tp.TypeAlias = rec.CellRecord
_Cmd: tp.TypeAlias = rec.OutboxRecord
_Res: tp.TypeAlias = rec.WorkloadDispatchReservation
_Member: tp.TypeAlias = tuple[rec.LeaseRecord, rec.CellRecord]

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_LOCAL_PROVIDERS = frozenset({"local"})
_SECRET_MATERIALIZING_EXECUTORS = frozenset({"eyvan-native"})
_DISPATCH_RESERVATION_KEY = "dispatch_reservation"
_RETRIABLE_DISPATCH_OUTBOX_STATES = frozenset({_OS.PENDING, _OS.PROCESSING, _OS.FAILED})
_SHELL_SYNTAX = frozenset("\n;&|<>()$`*?[]{}~#")
_SHELL_ONLY_FIRST_WORDS = frozenset(
    ". : ! { [[ alias break case cd command continue eval exec exit export for function if "
    "read readonly return set shift source times trap type ulimit umask unset until wait while".split()
)
_WRAPPER_INTERPRETER_FLAGS = ("-I",)
_STALE_BUILD_REQUEUE_ATTEMPT_LIMIT = 32
_CANCELLABLE_LEASE_STATES = frozenset({_LS.PENDING, _LS.ACTIVE, _LS.REVOKING, _LS.QUARANTINED})
_PENDING_DISPATCH_LEASE_STATES = frozenset({_LS.PENDING, _LS.QUARANTINED})
_MANAGED_URI_SPECS: dict[str, tuple[str, str, str, str]] = {
    "callable": ("callable_download_transfer", "CALLABLE", "--uri", "--uri-token-env"),
    "workspace": ("workspace_download_transfer", "WORKSPACE", "--workspace-uri", "--workspace-token-env"),
    "result": ("result_upload_transfer", "RESULT", "--result-uri", "--result-token-env"),
}


def _needs_shell(command: str) -> bool:
    quote = None
    escaped = False
    for ch in command:
        if escaped:
            escaped = False
        elif quote == "'":
            quote = None if ch == "'" else quote
        elif ch == "\\":
            escaped = True
        elif quote == '"':
            if ch == '"':
                quote = None
            elif ch in "$`":
                return True
        elif ch in "'\"":
            quote = ch
        elif ch in _SHELL_SYNTAX:
            return True
    if quote is not None or escaped:
        return True
    try:
        words = shlex.split(command)
    except ValueError:
        return True
    if not words:
        return True
    name, assigns, _ = words[0].partition("=")
    return words[0] in _SHELL_ONLY_FIRST_WORDS or bool(assigns and name.isidentifier())


def _exec_argument(command: str) -> str:
    return shlex.join(("/bin/sh", "-c", command)) if _needs_shell(command) else command


class PermanentDispatchRefusal(RuntimeError):
    """A dispatch refusal that retries cannot fix; settled terminally as FAILED."""


class _ExpiredEvaluation(PermanentDispatchRefusal):
    """The grant expired after reservation but before invoking the agent."""


class UnreachableCallbackRefusal(PermanentDispatchRefusal):
    """A job requires a control-plane callback address the target cell cannot reach."""


class InsecureManagedArtifactTransport(PermanentDispatchRefusal):
    """A managed-artifact or secret transfer would send a capability token over plain HTTP."""


class AttemptRankSpaceTooLarge(PermanentDispatchRefusal):
    """The composed rank space of an attempt exceeds ``MAX_ATTEMPT_RANK_COUNT``."""


class StaleBuildDispatchRefusal(PermanentDispatchRefusal):
    """Target cell(s) run a stale build digest and must be drained/requeued."""

    def __init__(self, message: str, cells: tp.Sequence[_Cell]):
        super().__init__(message)
        self.cells = tuple(cells)


class GangRendezvousCollision(PermanentDispatchRefusal):
    """Two native gangs would bind the same fixed rendezvous coordinator endpoint."""


class CrossRegionTransferBannedDispatchRefusal(PermanentDispatchRefusal):
    """A workload declared a cross-region ``gs://`` URI forbidden by policy."""

    def __init__(self, message: str, *, audit_payload: dict[str, tp.Any]):
        super().__init__(message)
        self.audit_payload = audit_payload


@dataclass(frozen=True, slots=True)
class _PreparedDispatch:
    workload: _WL
    members: tuple[_Lease, ...]
    cells: tuple[_Cell, ...]
    target_lease: _Lease
    target_cell: _Cell
    request: _am.WorkloadRequest | _am.GangWorkloadRequest
    reservation: _Res


def _ban_audit_payload(wl: _WL, *, stage: str, reason: str, **fields: tp.Any) -> dict[str, tp.Any]:
    return {
        "org_id": wl.org_id,
        "project_id": wl.project_id,
        "workload_id": wl.id,
        "stage": stage,
        **fields,
        "reason": reason,
    }


def _chip_share_dispatch(submission_id: str, chips: tp.Sequence[int], cell: _Cell) -> tuple[str, dict[str, str]]:
    from eyvan.capacity.hardware_catalog import shape_for
    from eyvan.domain.tpu_chips import host_local_chips

    shape = shape_for(cell.accelerator_type or "") if cell.accelerator_type else None
    if shape is None or shape.chips_per_host is None:
        raise PermanentDispatchRefusal(
            f"cell {cell.id!r} holds a TPU chip-share lease, but the hardware catalog does not record the chips "
            f"per host of {cell.accelerator_type!r}"
        )
    try:
        host, local = host_local_chips(chips, shape.chips_per_host)
        return chip_submission_id(submission_id, host), tpu_chip_environment(local)
    except ValueError as exc:
        raise PermanentDispatchRefusal(f"Invalid TPU chip layout for cell {cell.id!r}: {exc}") from exc


def _checkpoint_layout_digest(paired: tuple[_Member, ...], chip_env: dict[str, str]) -> str | None:
    """Ordered cell widths determine all rank offsets and the world size.

    Unlike the log cursor digest, this must survive new cell IDs, generations,
    endpoints and equivalent physical chip assignments. Keep the persisted
    workload bounded even for a large gang.
    """
    # Equal counts on two unidentified accelerators are not evidence of
    # compatibility. Launches without a restore can still use manual cells.
    for lease, cell in paired:
        resources = lease.resources.per_replica
        if (resources.tpu or resources.gpu) and (cell.accelerator_type or "").casefold() in {"", "unknown"}:
            return None
    layout = [
        (
            cell.runtime_process_count,
            cell.worker_count,
            cell.executor,
            cell.accelerator_type,
            cell.capacity.tpu,
            cell.capacity.gpu,
            lease.resources.replicas,
            lease.resources.per_replica.tpu,
            lease.resources.per_replica.gpu,
        )
        for lease, cell in paired
    ]
    payload = (layout, chip_env.get("TPU_CHIPS_PER_PROCESS_BOUNDS"))
    raw = json.dumps(payload, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def _cloud_region(value: object) -> str | None:
    return s if isinstance(value, str) and (s := value.strip()) and s.lower() != "local" else None


def _cloud_regions(cells: tp.Sequence[_Cell]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(r for c in cells if (r := _cloud_region(c.region))))


def _reservation_audit_payload(r: _Res) -> dict[str, tp.Any]:
    return {
        "outbox_id": r.outbox_id,
        "outbox_attempt": r.outbox_attempt,
        "attempt": r.workload_attempt,
        "generation": r.generation,
        "lease_ids": list(r.lease_ids),
    }


def _call_if_attr(obj: object, method: str, *args: object) -> tuple[bool, tp.Any]:
    try:
        return True, getattr(obj, method)(*args)
    except AttributeError:
        return False, None


def _format_build_skew(reported: str | None, workers: tp.Sequence[dict[str, object]] | None, head_digest: str) -> str:
    parts = [f"agent {reported[:12]}"] if reported is not None and reported != head_digest else []
    parts.extend(
        f"worker {d[:12]}"
        for w in (workers or ())
        if isinstance(w, dict) and isinstance(d := w.get("source_digest"), str) and d != head_digest
    )
    return " and ".join(parts)


async def _tx_load_all(
    getter: tp.Callable[[str], tp.Awaitable[_T | None]], ids: tp.Sequence[str], missing_msg: str
) -> tuple[_T, ...]:
    items = [await getter(item_id) for item_id in ids]
    if any(item is None for item in items):
        raise StaleOutboxCommand(missing_msg)
    return tp.cast(tuple[_T, ...], tuple(items))


async def _tx_load_wl_leases(
    tx: _Tx, workload_id: str, lease_ids: tp.Sequence[str], missing_msg: str
) -> tuple[_WL, tuple[_Lease, ...]]:
    wl = await tx.get_workload(workload_id)
    members = await _tx_load_all(tx.get_lease, lease_ids, missing_msg)
    if wl is None:
        raise StaleOutboxCommand(missing_msg)
    return wl, members


def _command_lease_ids(cmd: _Cmd) -> tuple[tuple[str, ...], bool]:
    raw_val = cmd.payload.get("lease_ids")
    raw = tuple(str(v) for v in raw_val) if isinstance(raw_val, list) else ()
    return (raw, True) if len(raw) > 1 else ((str(cmd.payload["lease_id"]),), False)


class _ControllerWorkloadCommands:
    """Rendering and dispatching workload, gang, cancel, and checkpoint commands."""

    @staticmethod
    def _workload_lease_ids(wl: _WL) -> tuple[str, ...]:
        return wl.lease_ids or (() if wl.lease_id is None else (wl.lease_id,))

    @staticmethod
    def _ordered_gang_member_pairs(members: tp.Sequence[_Member]) -> tuple[_Member, ...]:
        ordered = tuple(sorted(members, key=lambda m: m[0].cell_id))
        if len(ordered) < 2:
            raise RuntimeError("a native workload gang requires at least two leased cells")
        if len({lease.cell_id for lease, _ in ordered}) != len(ordered):
            raise RuntimeError("a native workload gang cannot contain duplicate cells")
        if None in (endpoints := {cell.endpoint for _, cell in ordered}) or len(endpoints) != 1:
            raise RuntimeError("native workload gang cells must use one trusted cell-agent endpoint")
        return ordered

    @classmethod
    def _ordered_members(cls, members: tp.Sequence[_Member]) -> tuple[_Member, ...]:
        return cls._ordered_gang_member_pairs(members) if len(members) > 1 else tuple(members)

    @classmethod
    def _gang_members(
        cls, members: tp.Sequence[_Member], *, idempotency_prefix: str, correlation_id: str | None = None
    ) -> tuple[_am.GangWorkloadMember, ...]:
        return tuple(
            _am.GangWorkloadMember(
                cell_id=lease.cell_id,
                agent_endpoint=cls._required_agent_endpoint(cell),
                mutation=_am.MutationModel(
                    idempotency_key=f"{idempotency_prefix}:{lease.id}",
                    generation=lease.generation,
                    fencing_token=lease.fencing_token,
                    correlation_id=correlation_id,
                ),
            )
            for lease, cell in cls._ordered_gang_member_pairs(members)
        )

    async def _stop_remote_workload(
        self,
        wl: _WL,
        pairs: tp.Sequence[_Member],
        remote_id: str,
        *,
        idempotency_key: str,
        generation: int,
        correlation_id: str | None = None,
    ) -> None:
        if len(pairs) > 1:
            ordered = self._ordered_gang_member_pairs(pairs)
            c_lease, c_cell = ordered[0]
            req = _am.GangWorkloadMutationRequest(
                members=self._gang_members(ordered, idempotency_prefix=idempotency_key, correlation_id=correlation_id)
            )
            await asyncio.to_thread(self._agent_factory(c_cell).stop_gang, c_lease.cell_id, wl.id, remote_id, req)
            return
        lease, cell = pairs[0]
        mut = _am.MutationModel(
            idempotency_key=idempotency_key,
            generation=generation,
            fencing_token=lease.fencing_token,
            correlation_id=correlation_id,
        )
        await asyncio.to_thread(
            self._agent_factory(cell).stop, cell.id, remote_id, _am.WorkloadMutationRequest(mutation=mut)
        )

    @staticmethod
    def _cell_worker_endpoints(cell: _Cell) -> tuple[str, ...]:
        declared = cell.provider_options.get("hosts")
        if not isinstance(declared, list) or len(declared) != cell.runtime_process_count:
            return ()
        endpoints = tuple(e.strip() for e in declared if isinstance(e, str) and e.strip())
        return endpoints if len(endpoints) == cell.runtime_process_count == len(set(endpoints)) else ()

    @classmethod
    def _rendezvous_site(cls, cell: _Cell) -> tuple[str, str]:
        endpoints = cls._cell_worker_endpoints(cell)
        host = urlparse(endpoints[0]).hostname if endpoints else None
        return ("host", host) if host else ("cell", cell.id)

    async def _refuse_shared_gang_rendezvous(self, tx: _Tx, wl: _WL, coord_cell: _Cell) -> None:
        site = self._rendezvous_site(coord_cell)
        cells_by_wl: dict[str, list[str]] = {}
        for lease in await tx.list_leases():
            if lease.workload_id != wl.id and lease.state in ACTIVE_LEASE_STATES:
                cells_by_wl.setdefault(lease.workload_id, []).append(lease.cell_id)
        for other_id, cell_ids in sorted(cells_by_wl.items()):
            if len(cell_ids) < 2:
                continue
            other = await tx.get_workload(other_id)
            if (
                other is None
                or other.state in TERMINAL_WORKLOAD_STATES
                or other.spec.required_executor != "eyvan-native"
            ):
                continue
            other_cell = await tx.get_cell(min(cell_ids))
            if other_cell is None or self._rendezvous_site(other_cell) != site:
                continue
            ports = ", ".join(str(p) for p in NATIVE_RENDEZVOUS_PORTS)
            where = f"host {site[1]!r}" if site[0] == "host" else f"cell {site[1]!r}"
            raise GangRendezvousCollision(
                f"workload {wl.id!r} would form its gang rendezvous on {where}, where native gang "
                f"{other_id!r} already holds one; both are handed the same fixed ports ({ports}), so a rank "
                "of one gang can join the other gang's coordinator. Native execution cells are marked "
                "exclusive_workloads precisely so a second workload is never placed on a busy one; this "
                "dispatch means either exclusive_workloads is off for these cells, or two cells name one "
                "machine. Eyvan will not move the rendezvous port to work around it -- these numbers are "
                "what a deployment's firewall opens."
            )

    @classmethod
    def _freeze_attempt_topology(
        cls, wl: _WL, cells: tp.Sequence[_Cell], *, chip_share: bool = False
    ) -> rec.WorkloadAttemptTopology:
        topo_cells = [
            rec.WorkloadTopologyCell(
                cell_id=c.id,
                generation=c.generation,
                runtime_process_count=c.runtime_process_count,
                global_rank_offset=0,
                worker_endpoints=cls._cell_worker_endpoints(c),
            )
            for c in cells
        ]
        try:
            return rec.WorkloadAttemptTopology.freeze(
                workload_id=wl.id,
                attempt=wl.attempt,
                generation=wl.generation,
                cells=topo_cells,
                resume_uri=wl.checkpoint_uri,
                chip_share=chip_share,
            )
        except ValueError as exc:
            raise AttemptRankSpaceTooLarge(
                f"workload {wl.id!r} cannot be dispatched with a bounded rank space "
                f"(ceiling {rec.MAX_ATTEMPT_RANK_COUNT}): {exc}; request fewer pods or replicas per "
                "workload, or split the job"
            ) from exc

    async def _load_workload_members(self, wl: _WL, *, read_only: bool = False) -> tuple[_Member, ...]:
        if not (lease_ids := self._workload_lease_ids(wl)):
            raise StaleOutboxCommand(f"workload {wl.id!r} has no current lease")
        async with self._read_session() if read_only else self.repository.transaction() as tx:
            leases = await _tx_load_all(tx.get_lease, lease_ids, f"workload {wl.id!r} references a missing lease")
            cids = [lease.cell_id for lease in leases]
            cells = await _tx_load_all(tx.get_cell, cids, f"workload {wl.id!r} references a missing execution cell")
        if any(lease.workload_id != wl.id for lease in leases):
            raise StaleOutboxCommand(f"workload {wl.id!r} lease membership changed")
        return tuple(zip(leases, cells, strict=True))

    @staticmethod
    def _dependency_entrypoint(
        dependencies: tp.Sequence[str], command: str, setup: rec.WorkloadSetup | None = None
    ) -> str:
        if not dependencies and setup is None:
            return command
        parts = ["python", *_WRAPPER_INTERPRETER_FLAGS, "-m", "eyvan.worker.runtime.dependency_entry"]
        for req in dependencies:
            parts.extend(("--require", req))
        if setup is not None:
            parts.extend(("--setup", json.dumps(setup.model_dump(mode="json"), sort_keys=True)))
        return f"{shlex.join((*parts, '--'))} {_exec_argument(command)}"

    def _wire_uri(
        self,
        kind: str,
        wl: _WL,
        env: dict[str, str],
        parts: list[str],
        uri: str,
        *,
        missing_msg: str = "managed callable artifacts are not configured on this control-plane replica",
    ) -> bool:
        method, tag, plain_flag, token_flag = _MANAGED_URI_SPECS[kind]
        if not uri.startswith("eyvan://"):
            parts.extend((plain_flag, uri))
            return False
        if self.artifact_access is None:
            raise RuntimeError(missing_msg)
        transfer = getattr(self.artifact_access, method)(
            uri, org_id=wl.org_id, project_id=wl.project_id, workload_id=wl.id
        )
        url_env = f"EYVAN_MANAGED_{tag}_URL"
        token_env = f"EYVAN_MANAGED_{tag}_TOKEN"
        env[url_env] = transfer.url
        env[token_env] = transfer.token
        parts.extend((f"{plain_flag}-env", url_env, token_flag, token_env))
        return True

    def _workspace_entrypoint(
        self, workload: _WL, workspace: rec.WorkspaceRef, command: str, environment: dict[str, str]
    ) -> tuple[str, dict[str, str]]:
        """Wrap a command so its workspace is materialized before it runs."""

        parts = ["python", *_WRAPPER_INTERPRETER_FLAGS, "-m", "eyvan.worker.runtime.workspace_entry"]
        parts.extend(("--workspace-sha256", workspace.sha256))
        if workspace.signature:
            parts.extend(("--workspace-signature", workspace.signature))
        msg = "managed workspaces are not configured on this control-plane replica"
        _ControllerWorkloadCommands._wire_uri(
            self, "workspace", workload, environment, parts, workspace.uri, missing_msg=msg
        )
        return f"{shlex.join((*parts, '--'))} {_exec_argument(command)}", environment

    def _allow_insecure_http(self) -> bool:
        return bool(self.settings.dev_auth_enabled or self.settings.allow_insecure_artifact_http)

    def _refuse_unreachable_callback(self, wl: _WL, cell: _Cell) -> None:
        if wl.spec.secret_mounts and (self.secret_capability is None or self.artifact_access is None):
            raise UnreachableCallbackRefusal("secret delivery is not configured on this control-plane replica")
        if wl.spec.secret_mounts and cell.executor not in _SECRET_MATERIALIZING_EXECUTORS:
            raise UnreachableCallbackRefusal(
                f"executor {cell.executor!r} does not materialize secret mounts, and this workload declares "
                f"{sorted(wl.spec.secret_mounts)}; it would run with those variables absent"
            )
        if not (wl.spec.secret_mounts or wl.spec.can_submit_children) or self.artifact_access is None:
            return
        base = self.artifact_access.public_url
        if (urlparse(base).hostname or "") not in _LOOPBACK_HOSTS or cell.provider in _LOCAL_PROVIDERS:
            return
        wants = "secret mounts" if wl.spec.secret_mounts else "in-job submission"
        raise UnreachableCallbackRefusal(
            f"this control plane advertises {base!r}, which a cell on provider {cell.provider!r} cannot reach; "
            f"{wants} require a callback address the worker can resolve -- set EYVAN_PUBLIC_URL"
        )

    def _children_url(self, workload: _WL) -> str:
        base = "" if self.artifact_access is None else self.artifact_access.public_url
        return f"{base}/api/v1/workloads/{workload.id}/children"

    def _secret_url(self, workload: _WL, name: str) -> str:
        if self.artifact_access is None:
            raise RuntimeError("secret delivery is not configured on this control-plane replica")
        base = self.artifact_access.public_url
        if base.startswith("http://") and not self._allow_insecure_http():
            raise InsecureManagedArtifactTransport(
                f"delivering secret {name!r} would send its capability, and the value it redeems, to {base} in "
                "clear text; put the control plane behind TLS and set EYVAN_PUBLIC_URL to its https:// address, "
                "or accept the risk explicitly with EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP=1"
            )
        w = workload
        q = urlencode({"org_id": w.org_id, "project_id": w.project_id, "workload_id": w.id, "name": name})
        return f"{base}/api/v1/secrets/content?{q}"

    def _secret_environment(self, wl: _WL) -> dict[str, str]:
        if not (mounts := wl.spec.secret_mounts):
            return {}
        if self.secret_capability is None or self.artifact_access is None:
            raise RuntimeError("secret delivery is not configured on this control-plane replica")
        if (reservation := wl.dispatch_reservation) is None:
            raise RuntimeError("secret capabilities require a committed dispatch reservation")
        env = {"EYVAN_SECRET_COUNT": str(len(mounts))}
        for index, name in enumerate(sorted(mounts)):
            env[f"EYVAN_SECRET_{index}_NAME"] = name
            env[f"EYVAN_SECRET_{index}_URL"] = self._secret_url(wl, name)
            env[f"EYVAN_SECRET_{index}_TOKEN"] = self.secret_capability.issue(
                workload_id=wl.id,
                org_id=wl.org_id,
                project_id=wl.project_id,
                attempt=wl.attempt,
                generation=wl.generation,
                dispatch_fence=reservation.fence,
                name=name,
            )
        return env

    def _callback_url_reachable(self, url: str, *, cell_provider: str | None) -> bool:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if not host or (host in _LOOPBACK_HOSTS and (cell_provider is None or cell_provider not in _LOCAL_PROVIDERS)):
            return False
        return parsed.scheme != "http" or self._allow_insecure_http()

    def _tracking_uri_for_workload(self, wl: _WL) -> str | None:
        if not self.settings.tracking_store_uri:
            return None
        from eyvan.track._format import validate_run_id

        try:
            return join_uri(self.settings.tracking_store_uri, validate_run_id(wl.org_id), validate_run_id(wl.project_id))
        except ValueError:
            return None

    def _workload_gcs_uris(self, wl: _WL) -> tuple[str, ...]:
        spec = wl.spec
        ex = wl.spec.execution
        candidates: list[str] = [
            *(v for v in (spec.checkpoint_output_uri, wl.checkpoint_uri, spec.checkpoint_hook) if v),
            *spec.named_assets,
            *spec.environment.values(),
            *(
                [ex.command]
                if ex.kind == "command"
                else [ex.artifact_uri, *(v for v in (ex.result_uri, ex.workspace_uri) if v)]
            ),
        ]
        if (ws := spec.resolved_workspace()) is not None:
            candidates.append(ws.uri)
        if spec.setup is not None:
            candidates.extend([*(v for v in (spec.setup.script, spec.setup.url) if v), *spec.setup.args])
        if tracking_uri := self._tracking_uri_for_workload(wl):
            candidates.append(tracking_uri)
        return tuple(dict.fromkeys(uri for text in candidates for uri in _rg.extract_gcs_uris(text)))

    def _refuse_cross_region_transfer(
        self,
        wl: _WL,
        *,
        cells: tp.Sequence[_Cell],
        effective_policy: CrossRegionTransferPolicy,
        allowed_buckets: tp.Sequence[str],
        allow_multiregion: bool,
    ) -> None:
        if effective_policy is not _CRP.BAN:
            return
        regions = _cloud_regions(cells)
        if not (uris := self._workload_gcs_uris(wl) if regions else ()):
            return
        resolver = getattr(self, "location_resolver", None) or functools.partial(
            resolve_bucket_location, token_provider=default_gcp_token_provider()
        )
        for region in regions:
            for uri in uris:
                res = _rg.check_gcs_uri_locality(
                    uri,
                    host_region=region,
                    operation="dispatch",
                    allowed_buckets=allowed_buckets,
                    allow_multiregion=allow_multiregion,
                    location_resolver=resolver,
                    on_unknown="allow",
                )
                if not res.allowed:
                    msg = (
                        f"{_rg.CROSS_REGION_TRANSFER_BANNED_REASON}: TPU in {region} cannot access {res.uri} "
                        f"(bucket {res.bucket!r} is in {res.bucket_location}). "
                        "Use a same-region bucket (e.g. eyvan.storage_path()) or allowlist the bucket in project policy."
                    )
                    audit = _ban_audit_payload(
                        wl,
                        stage="dispatch",
                        host_region=region,
                        bucket=res.bucket,
                        bucket_location=res.bucket_location,
                        uri=res.uri,
                        reason=msg,
                    )
                    raise CrossRegionTransferBannedDispatchRefusal(msg, audit_payload=audit)

    def _issue_workload_token(self, wl: _WL) -> str:
        assert self.workload_capability is not None
        return self.workload_capability.issue(
            workload_id=wl.id, org_id=wl.org_id, project_id=wl.project_id, generation=wl.generation
        )

    def _render_execution(
        self,
        workload: _WL,
        *,
        runtime_environment: tp.Mapping[str, str],
        cell_provider: str | None = None,
        cell_region: str | None = None,
        cross_region_policy: CrossRegionTransferPolicy = _CRP.ALLOW,
        cross_region_allowed_buckets: tp.Sequence[str] = (),
        cross_region_allow_multiregion: bool = True,
    ) -> tuple[str, dict[str, str]]:
        """Render the entrypoint and environment for both single-cell and gang dispatches."""

        wl = workload
        aa = self.artifact_access
        env = {
            k: v
            for k, v in {**runtime_environment, **wl.spec.environment}.items()
            if k not in {_rg.HOST_REGION_ENV, "EYVAN_WORKLOAD_OWNER"} and not k.startswith("EYVAN_CROSS_REGION_")
        }
        env["EYVAN_WORKLOAD_ID"] = wl.id
        if wl.created_by:
            env["EYVAN_WORKLOAD_OWNER"] = wl.created_by
        env["EYVAN_ATTEMPT"] = str(wl.attempt)
        env["EYVAN_RESUME_CHECKPOINT_URI"] = wl.checkpoint_uri or ""
        if cross_region_policy in {_CRP.WARN, _CRP.BAN} and (region := _cloud_region(cell_region)):
            env.update(
                {
                    _rg.CROSS_REGION_POLICY_ENV: cross_region_policy.value,
                    _rg.HOST_REGION_ENV: region,
                    _rg.CROSS_REGION_ALLOWED_BUCKETS_ENV: ",".join(cross_region_allowed_buckets),
                    _rg.CROSS_REGION_ALLOW_MULTIREGION_ENV: "1" if cross_region_allow_multiregion else "0",
                    _rg.CROSS_REGION_KILL_ENV: "1" if cross_region_policy is _CRP.BAN else "0",
                }
            )
        if (ca_b64 := control_plane_ca_b64()) is not None:
            env[CONTROL_PLANE_CA_B64_ENV] = ca_b64
        if wl.spec.can_submit_children and self.workload_capability is not None:
            env["EYVAN_WORKLOAD_TOKEN"] = self._issue_workload_token(wl)
            env["EYVAN_CHILDREN_URL"] = self._children_url(wl)
        if (
            wl.spec.metadata.get("eyvan.inference/role") == "replica"
            and self.workload_capability is not None
            and self._callback_url_reachable(self.settings.public_url, cell_provider=cell_provider)
        ):
            env.setdefault("EYVAN_WORKLOAD_TOKEN", self._issue_workload_token(wl))
            env["EYVAN_CONTROL_PLANE_URL"] = self.settings.public_url.rstrip("/")
            if self.settings.public_url.startswith("http://") and self._allow_insecure_http():
                env["EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP"] = "1"
        env.update(self._secret_environment(wl))
        if (tracking_uri := self._tracking_uri_for_workload(wl)) is not None:
            env["EYVAN_TRACKING_URI"] = tracking_uri

        ex = wl.spec.execution
        result_uri = ex.result_uri if ex.kind == "callable" else None
        # A command restoring a checkpoint may not have a result artifact. Use the same
        # generation-bound progress channel as a callable with an external result.
        if (
            (result_uri or wl.checkpoint_uri)
            and not (result_uri and result_uri.startswith("eyvan://"))
            and aa is not None
            and self._callback_url_reachable(aa.public_url, cell_provider=cell_provider)
        ):
            tr = aa.progress_report_transfer(
                org_id=wl.org_id, project_id=wl.project_id, workload_id=wl.id, generation=wl.generation
            )
            env["EYVAN_MANAGED_RESULT_TOKEN"] = tr.token
            env["EYVAN_PROGRESS_URL"] = tr.url
            if aa.public_url.startswith("http://"):
                env["EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP"] = "1"
        if ex.kind == "command":
            cmd = ex.command
            if (ws := wl.spec.resolved_workspace()) is not None:
                cmd, env = self._workspace_entrypoint(wl, ws, cmd, env)
            return self._dependency_entrypoint(wl.spec.dependencies, cmd, wl.spec.setup), env

        parts = [
            "python",
            "-m",
            "eyvan.worker.runtime.callable_worker",
            "--sha256",
            ex.sha256,
            "--python",
            ex.python,
            "--format-version",
            str(ex.format_version),
        ]
        managed = self._wire_uri("callable", wl, env, parts, ex.artifact_uri)
        if ex.signature:
            parts.extend(("--signature", ex.signature))
        if ex.workspace_uri:
            parts.extend(("--workspace-sha256", str(ex.workspace_sha256)))
            if ex.workspace_signature:
                parts.extend(("--workspace-signature", ex.workspace_signature))
            managed |= self._wire_uri("workspace", wl, env, parts, ex.workspace_uri)
        if ex.result_uri:
            result_managed = self._wire_uri("result", wl, env, parts, ex.result_uri)
            managed |= result_managed
            if result_managed:
                assert aa is not None
                env["EYVAN_PROGRESS_URL"] = aa.progress_report_url(
                    workload_id=wl.id, org_id=wl.org_id, project_id=wl.project_id
                )
        if managed and aa is not None and aa.public_url.startswith("http://"):
            if not self._allow_insecure_http():
                raise InsecureManagedArtifactTransport(
                    f"managed artifact transfer would send a capability token to {aa.public_url} "
                    "in clear text; put the control plane behind TLS and set EYVAN_PUBLIC_URL to its https:// "
                    "address, or accept the risk explicitly with EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP=1 "
                    "(defensible only where the plane is unreachable outside a private network)"
                )
            env["EYVAN_ALLOW_INSECURE_ARTIFACT_HTTP"] = "1"
        return self._dependency_entrypoint(wl.spec.dependencies, shlex.join(parts), wl.spec.setup), env

    @staticmethod
    def _outbox_dispatch_reservation(cmd: _Cmd) -> _Res | None:
        if (raw := cmd.payload.get(_DISPATCH_RESERVATION_KEY)) is None:
            return None
        try:
            return rec.WorkloadDispatchReservation.model_validate(raw)
        except ValidationError:
            return None

    async def _owned_dispatch_cmd(self, tx: _Tx, cmd: _Cmd) -> _Cmd:
        return await self._owned_outbox_command(
            tx, cmd, topic="workload.dispatch", aggregate_type="workload", check_attempts=True, label="dispatch"
        )

    @classmethod
    def _matches_dispatch_reservation(cls, wl: _WL | None, r: _Res) -> bool:
        return bool(
            wl is not None
            and (wl.dispatch_reservation, wl.generation, wl.attempt, cls._workload_lease_ids(wl))
            == (r, r.generation, r.workload_attempt, r.lease_ids)
        )

    @classmethod
    def _dispatch_is_already_finalized(cls, wl: _WL, leases: tp.Sequence[_Lease], cmd_id: str) -> bool:
        r = wl.dispatch_reservation
        return bool(
            r is not None
            and r.outbox_id == cmd_id
            and cls._matches_dispatch_reservation(wl, r)
            and wl.remote_id
            and wl.state in {_WS.DISPATCHING, _WS.RUNNING, _WS.CANCELLING}
            and leases
            and all(lease.state is _LS.ACTIVE for lease in leases)
        )

    @classmethod
    def _validate_gang_ownership(
        cls, wl: _WL, members: tp.Sequence[_Lease], lease_ids: tuple[str, ...], cmd: _Cmd, label: str
    ) -> None:
        if cls._workload_lease_ids(wl) != lease_ids or wl.lease_id != lease_ids[0]:
            raise StaleOutboxCommand(f"{label} command no longer owns the workload lease group")
        if any(lease.workload_id != wl.id or lease.generation != cmd.generation for lease in members):
            raise StaleOutboxCommand(f"{label} members no longer own the workload generation")

    async def _recover_quarantined_dispatch_cells(self, cmd: _Cmd, lease_ids: tuple[str, ...]) -> frozenset[str]:
        async with self.repository.transaction() as tx:
            wl, members = await _tx_load_wl_leases(
                tx, cmd.aggregate_id, lease_ids, "dispatch command references a missing workload or lease"
            )
            cids = [lease.cell_id for lease in members]
            cells = await _tx_load_all(tx.get_cell, cids, "dispatch command references a missing execution cell")
            await self._owned_dispatch_cmd(tx, cmd)
            if self._dispatch_is_already_finalized(wl, members, cmd.id):
                return frozenset()
            if wl.generation != cmd.generation or self._workload_lease_ids(wl) != lease_ids:
                raise StaleOutboxCommand("dispatch command no longer owns the workload lease generation")
        recovered: set[str] = set()
        for lease, cell in zip(members, cells, strict=True):
            if lease.state is _LS.QUARANTINED:
                obs = await asyncio.to_thread(self._agent_factory(cell).observe, cell.id)
                if obs.state not in READY_CAPACITY_STATUSES:
                    raise RuntimeError(f"cell {cell.id!r} has not recovered the quarantined lease")
                recovered.add(cell.id)
        return frozenset(recovered)

    async def _prepare_single_dispatch(
        self, command: _Cmd, *, recovered_cells: frozenset[str]
    ) -> tuple[_WL, _Lease, _Cell, _am.WorkloadRequest, _Res] | None:
        p = await self._prepare_dispatch(command, (str(command.payload["lease_id"]),), recovered_cells=recovered_cells)
        if p is None:
            return None
        return p.workload, p.members[0], p.cells[0], tp.cast(_am.WorkloadRequest, p.request), p.reservation

    async def _prepare_dispatch(
        self, cmd: _Cmd, lease_ids: tuple[str, ...], *, recovered_cells: frozenset[str]
    ) -> _PreparedDispatch | None:
        """Validate and reserve a single-cell or multi-cell gang submit in one short transaction."""

        is_gang = len(lease_ids) > 1
        checked_key: tuple[CrossRegionTransferPolicy, tuple[str, ...], bool, tuple[str, ...]] | None = None
        for _ in range(2):
            pending_check: tuple[tp.Any, ...] | None = None
            async with self.repository.transaction() as tx:
                wl, members = await _tx_load_wl_leases(
                    tx, cmd.aggregate_id, lease_ids, "dispatch command references a missing workload or lease"
                )
                current_cmd = await self._owned_dispatch_cmd(tx, cmd)
                if is_gang:
                    if self._dispatch_is_already_finalized(wl, members, cmd.id):
                        return None
                    self._validate_gang_ownership(wl, members, lease_ids, cmd, "gang dispatch")
                    cell_ids = [lease.cell_id for lease in members]
                else:
                    cell_ids = [str(cmd.payload["cell_id"])]
                cells = await _tx_load_all(tx.get_cell, cell_ids, "dispatch command references a missing execution cell")
                if not is_gang:
                    self._validate_workload_command(cmd, wl, members[0], cells[0])
                    if self._dispatch_is_already_finalized(wl, members, cmd.id):
                        return None
                if wl.state is _WS.CANCELLING:
                    if wl.dispatch_reservation is None or wl.dispatch_reservation.outbox_id != cmd.id:
                        raise StaleOutboxCommand("cancelled workload has no possibly-started dispatch to recover")
                elif wl.state is not _WS.LEASED:
                    raise StaleOutboxCommand(f"workload is {wl.state.value}, not leased")
                if any(lease.state not in _PENDING_DISPATCH_LEASE_STATES for lease in members):
                    raise StaleOutboxCommand("dispatch lease is not pending")
                if wl.training_output is not None and wl.training_output.expired(utcnow()):
                    raise PermanentDispatchRefusal("Training evaluation approval expired before dispatch")
                try:
                    await self.service._require_automatic_placement(tx, wl, cells)
                    if wl.resolved_pool_id is not None:
                        await self.service._require_current_placement(tx, wl, cells)
                except (ConflictError, InputError) as exc:
                    raise PermanentDispatchRefusal(str(exc)) from exc
                if bad := next((c for c in cells if c.state is not _CS.READY), None):
                    raise RuntimeError(f"cell {bad.id!r} is {bad.state.value}, not ready for dispatch")
                if any(lease.cell_generation != c.generation for lease, c in zip(members, cells, strict=True)):
                    raise StaleOutboxCommand("dispatch cell generation changed after placement")
                if any(
                    lease.state is _LS.QUARANTINED and c.id not in recovered_cells
                    for lease, c in zip(members, cells, strict=True)
                ):
                    raise RuntimeError("dispatch quarantine recovery was not proven before dispatch")
                for cell in cells:
                    await self.service._require_no_asset_eviction(tx, wl, cell)
                if is_gang:
                    if wl.spec.required_executor != "eyvan-native":
                        raise RuntimeError("multi-cell pod groups currently require the eyvan-native executor")
                    if None in (endpoints := {c.endpoint for c in cells}) or len(endpoints) != 1:
                        raise RuntimeError("native pod group cells must use the same trusted cell-agent endpoint")
                self._refuse_unreachable_callback(wl, cells[0])
                paired = tuple(sorted(zip(members, cells, strict=True), key=lambda item: item[0].cell_id))
                if is_gang:
                    await self._refuse_shared_gang_rendezvous(tx, wl, paired[0][1])

                policy = await tx.get_policy(wl.org_id, wl.project_id)
                eff_policy = rec.strictest_cross_region_transfer_policy(
                    policy.cross_region_transfer_policy if policy is not None else _CRP.ALLOW,
                    wl.spec.cross_region_transfer_policy,
                )
                allowed_buckets = tuple(policy.cross_region_allowed_buckets) if policy is not None else ()
                allow_multi = policy.cross_region_allow_multiregion if policy is not None else True
                cr_policy = (eff_policy, allowed_buckets, allow_multi)
                check_key = (*cr_policy, tuple(c.region for c in cells))
                if (
                    eff_policy is _CRP.BAN
                    and check_key != checked_key
                    and _cloud_regions(cells)
                    and self._workload_gcs_uris(wl)
                ):
                    pending_check = (wl, cells, eff_policy, allowed_buckets, allow_multi, check_key)
                else:
                    return await self._reserve_and_build_dispatch(
                        tx, cmd, current_cmd, wl, members, cells, paired, lease_ids, cr_policy
                    )
            if pending_check is not None:
                p_wl, p_cells, p_pol, p_allowed, p_multi, checked_key = pending_check
                fn = functools.partial(
                    self._refuse_cross_region_transfer,
                    p_wl,
                    cells=p_cells,
                    effective_policy=p_pol,
                    allowed_buckets=p_allowed,
                    allow_multiregion=p_multi,
                )
                if getattr(self, "location_resolver", None) is not None:
                    fn()
                else:
                    await asyncio.to_thread(fn)
        raise RuntimeError("cross-region policy changed concurrently during dispatch")

    async def _reserve_and_build_dispatch(
        self,
        tx: _Tx,
        cmd: _Cmd,
        current_cmd: _Cmd,
        wl: _WL,
        members: tuple[_Lease, ...],
        cells: tuple[_Cell, ...],
        paired: tuple[_Member, ...],
        lease_ids: tuple[str, ...],
        cr_policy: tuple[CrossRegionTransferPolicy, tuple[str, ...], bool],
    ) -> _PreparedDispatch:
        is_gang = len(lease_ids) > 1
        (eff_policy, allowed_buckets, allow_multi) = cr_policy
        if (prior := wl.dispatch_reservation) is not None:
            expected_prior = (current_cmd.id, current_cmd.generation, wl.attempt, lease_ids)
            if (prior.outbox_id, prior.generation, prior.workload_attempt, prior.lease_ids) != expected_prior or (
                self._outbox_dispatch_reservation(current_cmd) != prior
            ):
                raise StaleOutboxCommand("dispatch replay no longer owns its possibly-started reservation")
            reservation = prior.model_copy(update={"outbox_attempt": current_cmd.attempts})
        else:
            reservation = rec.WorkloadDispatchReservation(
                fence=f"dispatch_{uuid.uuid4().hex}",
                outbox_id=current_cmd.id,
                outbox_attempt=current_cmd.attempts,
                generation=current_cmd.generation,
                workload_attempt=wl.attempt,
                lease_ids=lease_ids,
            )
        leader_lease, leader_cell = members[0], cells[0]
        sub_id = f"{wl.id}-a{wl.attempt}-g{wl.generation}"
        chip_env: dict[str, str] = {}
        if not is_gang and leader_lease.tpu_chips:
            sub_id, chip_env = _chip_share_dispatch(sub_id, leader_lease.tpu_chips, leader_cell)
        topology = self._freeze_attempt_topology(wl, cells, chip_share=bool(chip_env))
        layout = _checkpoint_layout_digest(paired, chip_env)
        # A first launch can have an explicit restore hint. Only a retry is
        # consuming the plane's checkpoint from a previous attempt.
        if wl.checkpoint_uri and wl.attempt > 1 and (layout is None or wl.checkpoint_layout_digest != layout):
            reason = "unknown" if wl.checkpoint_layout_digest is None else "incompatible with this placement"
            raise PermanentDispatchRefusal(
                f"Checkpoint source layout is {reason}; retry requires the original rank and accelerator layout. "
                "Submit a new workload to start fresh."
            )
        # A replay may already have launched: never infer a legacy writer's
        # layout from the replay, or replace its original reservation evidence.
        if prior is not None and wl.checkpoint_layout_digest not in (None, layout):
            raise RuntimeError("dispatch layout changed while submit acceptance is unknown")
        now = utcnow()
        reserved = wl.model_copy(
            update={
                "dispatch_reservation": reservation,
                "checkpoint_layout_digest": layout if prior is None else wl.checkpoint_layout_digest,
                "updated_at": now,
            }
        )
        payload = {**current_cmd.payload, _DISPATCH_RESERVATION_KEY: reservation.model_dump(mode="json")}
        await tx.put_outbox(
            current_cmd.model_copy(
                update={"payload": payload, "last_error": None, "failure_code": None, "updated_at": now}
            )
        )
        await tx.put_workload(reserved)
        await self._audit_workload(
            tx, wl, "workload.dispatch_reserved", reserved.state.value, payload=_reservation_audit_payload(reservation)
        )
        if mounts := reserved.spec.secret_mounts:
            if self.secret_capability is None or self.artifact_access is None:
                raise RuntimeError("secret delivery is not configured on this control-plane replica")
            await self.service.record_secret_issuance(
                org_id=reserved.org_id,
                project_id=reserved.project_id,
                workload_id=reserved.id,
                attempt=reserved.attempt,
                generation=reserved.generation,
                dispatch_reservation=reserved.dispatch_reservation,
                names=tuple(sorted(mounts)),
                tx=tx,
            )
        inventory = {}
        if self.settings.device_metrics_interval_s and self.service.artifact_store is not None:
            topology, inventory = self._device_dispatch(reserved, topology, paired)
        if prior is not None and (original := await tx.get_workload_topology(reserved.id, reserved.attempt)):
            if original.restore_uri_digests and original.restore_uri_digests != topology.restore_uri_digests:
                raise RuntimeError("restore hints changed while submit acceptance is unknown")
            if original.device_scope_hashes != topology.device_scope_hashes or original.digest != topology.digest:
                inventory = {}
        else:
            await tx.put_workload_topology(topology)
        entrypoint, env = self._render_execution(
            reserved,
            runtime_environment=leader_cell.runtime.env,
            cell_provider=leader_cell.provider,
            cell_region=leader_cell.region,
            cross_region_policy=eff_policy,
            cross_region_allowed_buckets=allowed_buckets,
            cross_region_allow_multiregion=allow_multi,
        )
        if (
            reserved.spec.metadata.get("eyvan.inference/role") == "replica"
            and not self._callback_url_reachable(self.settings.public_url, cell_provider=leader_cell.provider)
            and (getter := getattr(self.service, "get_replica_runtime_config", None)) is not None
        ):
            cfg = await getter(workload=reserved)
            env["EYVAN_INFERENCE_RUNTIME_CONFIG_B64"] = base64.b64encode(
                json.dumps(cfg, separators=(",", ":")).encode("utf-8")
            ).decode("ascii")
        env.update(chip_env)
        meta = {
            **reserved.spec.metadata,
            "eyvan_workload_id": reserved.id,
            "eyvan_org_id": reserved.org_id,
            "eyvan_project_id": reserved.project_id,
            "eyvan_lease_id": leader_lease.id,
            **({"eyvan_lease_ids": ",".join(lease.id for lease in members)} if is_gang else {}),
        }
        spec: dict[str, tp.Any] = {
            "entrypoint": entrypoint,
            "submission_id": sub_id,
            "environment": env,
            "backend_options": reserved.spec.backend_options,
            "gang": {**reserved.spec.gang.model_dump(mode="json"), "placement_strategy": "PACK"},
            "metadata": meta,
        }
        if inventory:
            spec[DEVICE_SCOPES_KEY] = {
                cid: [scope.model_dump(mode="json") for scope in group] for cid, group in inventory.items()
            }
        if is_gang:
            if member_regions := {c.id: r for _, c in paired if (r := _cloud_region(c.region))}:
                spec["member_regions"] = member_regions
            spec["placement"] = reserved.spec.placement.value
            g_members = self._gang_members(
                paired, idempotency_prefix=cmd.idempotency_key, correlation_id=cmd.correlation_id
            )
            request: _am.WorkloadRequest | _am.GangWorkloadRequest = _am.GangWorkloadRequest(
                members=g_members, spec=spec
            )
        else:
            request = _am.WorkloadRequest(mutation=self._mutation(cmd, leader_lease.fencing_token), spec=spec)
        return _PreparedDispatch(reserved, members, cells, paired[0][0], paired[0][1], request, reservation)

    @staticmethod
    def _require_no_prior_dispatch_admission(cmd: _Cmd) -> None:
        if _DISPATCH_RESERVATION_KEY in cmd.payload:
            raise RuntimeError("dispatch acceptance is still unknown; a replay refusal cannot release its reservation")

    async def _load_reserved_dispatch(self, tx: _Tx, cmd: _Cmd, r: _Res) -> tuple[_WL, tuple[_Lease, ...], _Cmd]:
        wl = await tx.get_workload(cmd.aggregate_id)
        if not self._matches_dispatch_reservation(wl, r):
            raise StaleOutboxCommand("dispatch response no longer owns its workload reservation")
        assert wl is not None
        msg = "dispatch response no longer owns every lease generation"
        members = await _tx_load_all(tx.get_lease, r.lease_ids, msg)
        if any(lease.workload_id != wl.id or lease.generation != r.generation for lease in members):
            raise StaleOutboxCommand(msg)
        current_cmd = await self._owned_dispatch_cmd(tx, cmd)
        if self._outbox_dispatch_reservation(current_cmd) != r:
            raise StaleOutboxCommand("dispatch response no longer owns its outbox reservation")
        return wl, members, current_cmd

    async def _release_dispatch_reservation(self, cmd: _Cmd, r: _Res) -> bool:
        self._require_no_prior_dispatch_admission(cmd)
        async with self.repository.transaction() as tx:
            try:
                wl, members, current_cmd = await self._load_reserved_dispatch(tx, cmd, r)
            except StaleOutboxCommand:
                return False
            if wl.state not in {_WS.LEASED, _WS.CANCELLING} or any(
                lease.state not in _PENDING_DISPATCH_LEASE_STATES for lease in members
            ):
                return False
            now = utcnow()
            payload = {k: v for k, v in current_cmd.payload.items() if k != _DISPATCH_RESERVATION_KEY}
            await tx.put_outbox(current_cmd.model_copy(update={"payload": payload, "updated_at": now}))
            released = wl.model_copy(update={"dispatch_reservation": None, "updated_at": now})
            await tx.put_workload(released)
            await self._audit_workload(
                tx,
                wl,
                "workload.dispatch_reservation_failed",
                released.state.value,
                payload=_reservation_audit_payload(r),
            )
            return True

    async def _finalize_dispatch_response(self, cmd: _Cmd, r: _Res, remote_id: str) -> None:
        async with self.repository.transaction() as tx:
            wl, members, _ = await self._load_reserved_dispatch(tx, cmd, r)
            if self._dispatch_is_already_finalized(wl, members, cmd.id):
                if wl.remote_id != remote_id:
                    raise StaleOutboxCommand("dispatch replay returned a different remote workload id")
                return
            if wl.state not in {_WS.LEASED, _WS.CANCELLING}:
                raise StaleOutboxCommand(f"dispatch response found workload {wl.state.value}")
            if any(lease.state not in _PENDING_DISPATCH_LEASE_STATES for lease in members):
                raise StaleOutboxCommand("dispatch response found a lease that is no longer pending")

            now = utcnow()
            expires_at = now + timedelta(seconds=self.settings.lease_ttl_s)
            for lease in members:
                upd = {
                    "state": _LS.ACTIVE,
                    "expires_at": expires_at,
                    "run_started_at": lease.run_started_at or now,
                    "updated_at": now,
                }
                await tx.put_lease(lease.model_copy(update=upd))
                await self._audit_lease(tx, lease, "lease.activated", new_state=_LS.ACTIVE.value)
            next_state = _WS.DISPATCHING if wl.state is _WS.LEASED else wl.state
            dispatched = wl.model_copy(update={"state": next_state, "remote_id": remote_id, "updated_at": now})
            await tx.put_workload(dispatched)
            elapsed = round((now - cmd.created_at).total_seconds(), 3)
            await self._audit_workload(
                tx,
                wl,
                "workload.dispatched",
                dispatched.state.value,
                payload={"remote_id": remote_id, "lease_ids": list(r.lease_ids), "dispatch_elapsed_s": elapsed},
            )

    async def _settle_unlaunchable_attempt(
        self, cmd: _Cmd, lease_ids: tp.Sequence[str], refusal: PermanentDispatchRefusal
    ) -> None:
        self._require_no_prior_dispatch_admission(cmd)
        async with self.repository.transaction() as tx:
            wl = await tx.get_workload(str(cmd.payload["workload_id"]))
            lease = await tx.get_lease(str(lease_ids[0])) if lease_ids else None
        if wl is None or lease is None:
            raise StaleOutboxCommand("unlaunchable attempt references a missing workload or lease")
        if wl.generation != cmd.generation:
            raise StaleOutboxCommand(f"workload generation is {wl.generation}, command is {cmd.generation}")
        try:
            await self._release_terminal(
                wl, lease, _WS.FAILED, "workload.failed", failure_reason=str(refusal), expected_dispatch_command=cmd
            )
        except ConflictError as exc:
            raise StaleOutboxCommand("unlaunchable attempt lost ownership of the dispatch") from exc
        if isinstance(refusal, CrossRegionTransferBannedDispatchRefusal):
            async with self.repository.transaction() as tx:
                await self._audit_workload(
                    tx, wl, "workload.cross_region_transfer_banned", _WS.FAILED.value, payload=refusal.audit_payload
                )

    async def _refuse_stale_cell_builds(self, cells: tp.Sequence[_Cell]) -> None:
        if not (head_digest := _build_identity_mod.build_identity().source_digest):
            return

        async def _check_one(cell: _Cell) -> tuple[_Cell, str] | None:
            agent = self._agent_factory(cell)

            def _read() -> tuple[str | None, list[dict[str, object]] | None]:
                ok, build = _call_if_attr(agent, "build")
                if not ok:
                    return None, None
                _, workers = _call_if_attr(agent, "worker_builds", cell.id)
                return (build.source_digest if build is not None else None), workers

            reported, workers = await asyncio.to_thread(_read)
            skew = _format_build_skew(reported, workers, head_digest)
            return (cell, skew) if skew else None

        conc = max(1, getattr(getattr(self, "settings", None), "cell_reconcile_concurrency", 8))
        if not (stale := [item for item in await run_bounded(cells, _check_one, concurrency=conc) if item is not None]):
            return
        cell, parts = stale[0]
        raise StaleBuildDispatchRefusal(
            f"cell {cell.id!r} runs {parts} but this plane stages {head_digest[:12]}; recycle it with "
            f"'eyvan cell-drain {cell.id}' then 'eyvan cell-delete {cell.id}', or redeploy the cell's runtime "
            "before dispatching",
            cells=[offending for offending, _ in stale],
        )

    async def _recycle_stale_builds_and_requeue(
        self, cmd: _Cmd, lease_ids: tp.Sequence[str], refusal: StaleBuildDispatchRefusal, reservation: _Res
    ) -> None:
        self._require_no_prior_dispatch_admission(cmd)
        for cell in refusal.cells:
            await self._try_drain_cell(cell.id, idempotency_key=f"stale-build:{cell.id}:g{cell.generation}")
        if not await self._release_dispatch_reservation(cmd, reservation):
            raise StaleOutboxCommand("stale-build recycle lost ownership of the dispatch")
        async with self.repository.transaction() as tx:
            wl = await tx.get_workload(str(cmd.payload["workload_id"]))
        if wl is None or wl.generation != cmd.generation:
            raise StaleOutboxCommand("stale-build recycle references a moved workload")
        if wl.attempt >= _STALE_BUILD_REQUEUE_ATTEMPT_LIMIT:
            await self._settle_unlaunchable_attempt(cmd, tuple(lease_ids), refusal)
            return
        reason = (
            f"cell {' '.join(c.id for c in refusal.cells)} ran a stale build and was drained; "
            "waiting for replacement capacity"
        )
        await self.service.settle_preempted_workload(
            self._principal,
            wl.id,
            scheduling_reason=reason,
            action="workload.stale_build_recycled",
            expected_generation=wl.generation,
            expected_lease_id=wl.lease_id,
            expected_state=wl.state,
            recycle=True,
        )

    async def _dispatch_workload(self, cmd: _Cmd) -> None:
        """Dispatch a single-cell or multi-cell native gang workload."""

        lease_ids, is_gang = _command_lease_ids(cmd)
        recovered_cells = await self._recover_quarantined_dispatch_cells(cmd, lease_ids)
        prepared: _PreparedDispatch | None = None
        try:
            if is_gang:
                prepared = await self._prepare_dispatch(cmd, lease_ids, recovered_cells=recovered_cells)
            elif (s := await self._prepare_single_dispatch(cmd, recovered_cells=recovered_cells)) is not None:
                prepared = _PreparedDispatch(s[0], (s[1],), (s[2],), s[1], s[2], s[3], s[4])
            if prepared is None:
                return
            await self._refuse_stale_cell_builds(prepared.cells)
        except StaleBuildDispatchRefusal as exc:
            assert prepared is not None
            await self._recycle_stale_builds_and_requeue(cmd, lease_ids, exc, prepared.reservation)
            return
        except PermanentDispatchRefusal as exc:
            await self._settle_unlaunchable_attempt(cmd, lease_ids, exc)
            return
        grant = prepared.workload.training_output

        def check_approval() -> None:
            if grant is not None and grant.expired(utcnow()):
                raise _ExpiredEvaluation("Training evaluation approval expired during dispatch")

        try:
            check_approval()
            agent = self._agent_factory(prepared.target_cell)

            def submit() -> _am.WorkloadObservation:
                # Both agent construction and waiting for an executor slot can block.
                check_approval()
                if isinstance(prepared.request, _am.GangWorkloadRequest):
                    return agent.submit_gang(prepared.target_lease.cell_id, prepared.request)
                return agent.submit(prepared.target_cell.id, prepared.request)

            remote = await asyncio.to_thread(submit)
        except (_ExpiredEvaluation, CellAgentInvalidConfigurationError) as exc:
            if not await self._release_dispatch_reservation(cmd, prepared.reservation):
                raise StaleOutboxCommand("dispatch refusal lost ownership of the reservation") from exc
            refusal = (
                exc
                if isinstance(exc, _ExpiredEvaluation)
                else PermanentDispatchRefusal(
                    f"the cell refused this launch as invalid: {redact_secret_material(str(exc))}"
                )
            )
            await self._settle_unlaunchable_attempt(cmd, lease_ids, refusal)
            return
        await self._finalize_dispatch_response(cmd, prepared.reservation, remote.remote_id)

    @staticmethod
    def _validate_workload_command(cmd: _Cmd, wl: _WL, lease: _Lease, cell: _Cell) -> None:
        if cmd.generation != wl.generation or lease.generation != wl.generation:
            raise StaleOutboxCommand(f"workload/lease generation {wl.generation}/{lease.generation} != {cmd.generation}")
        if wl.lease_id != lease.id or lease.workload_id != wl.id:
            raise StaleOutboxCommand("command lease no longer owns the workload")
        payload_cell = cmd.payload.get("cell_id")
        if lease.cell_id != cell.id or (payload_cell is not None and str(payload_cell) != cell.id):
            raise StaleOutboxCommand("command cell no longer owns the lease")
        if lease.cell_generation != cell.generation:
            raise StaleOutboxCommand(f"lease cell generation {lease.cell_generation} != {cell.generation}")

    async def _workload_command_state(
        self, cmd: _Cmd, *, workload_states: set[WorkloadState], lease_states: set[LeaseState]
    ) -> tuple[_WL, _Lease, _Cell]:
        async with self.repository.transaction() as tx:
            wl = await tx.get_workload(str(cmd.payload["workload_id"]))
            lease = await tx.get_lease(str(cmd.payload["lease_id"]))
            cell = await tx.get_cell(lease.cell_id) if lease is not None else None
        if wl is None or lease is None or cell is None:
            raise StaleOutboxCommand("workload command references a missing workload, lease, or cell")
        self._validate_workload_command(cmd, wl, lease, cell)
        if wl.state not in workload_states:
            raise StaleOutboxCommand(f"workload is {wl.state.value}, expected one of {workload_states}")
        if lease.state not in lease_states:
            raise StaleOutboxCommand(f"lease is {lease.state.value}, expected one of {lease_states}")
        return wl, lease, cell

    async def _dispatch_reservation_may_have_started(self, workload_id: str) -> bool:
        async with self.repository.transaction() as tx:
            wl = await tx.get_workload(workload_id)
            if (
                wl is None
                or wl.remote_id is not None
                or (r := wl.dispatch_reservation) is None
                or not self._matches_dispatch_reservation(wl, r)
            ):
                return False
            cmd = await tx.get_outbox(r.outbox_id)
            return bool(
                cmd is not None
                and (cmd.topic, cmd.aggregate_type, cmd.aggregate_id, cmd.generation)
                == ("workload.dispatch", "workload", wl.id, r.generation)
                and cmd.state in _RETRIABLE_DISPATCH_OUTBOX_STATES
                and self._outbox_dispatch_reservation(cmd) == r
            )

    async def _dispatch_cancel(self, cmd: _Cmd) -> None:
        """Stop a single-cell or multi-cell gang workload before settling its leases."""

        lease_ids, is_gang = _command_lease_ids(cmd)
        if is_gang:
            async with self.repository.transaction() as tx:
                wl, members = await _tx_load_wl_leases(
                    tx,
                    str(cmd.payload["workload_id"]),
                    lease_ids,
                    "gang cancel command references a missing workload or lease",
                )
                if wl.state is not _WS.CANCELLING:
                    raise StaleOutboxCommand(f"workload is {wl.state.value}, not cancelling")
                self._validate_gang_ownership(wl, members, lease_ids, cmd, "gang cancel")
                if any(lease.state not in _CANCELLABLE_LEASE_STATES for lease in members):
                    raise StaleOutboxCommand("gang cancel lease is no longer active")
                cells = await _tx_load_all(
                    tx.get_cell,
                    [lease.cell_id for lease in members],
                    "gang cancel command references a missing execution cell",
                )
            pairs = tuple(zip(members, cells, strict=True))
            leader_lease = members[0]
        else:
            wl, leader_lease, cell = await self._workload_command_state(
                cmd, workload_states={_WS.CANCELLING}, lease_states=set(_CANCELLABLE_LEASE_STATES)
            )
            pairs = ((leader_lease, cell),)

        remote_id = wl.remote_id or cmd.payload.get("remote_id")
        if not remote_id and await self._dispatch_reservation_may_have_started(wl.id):
            raise RuntimeError("workload dispatch is still resolving its remote id; cancellation will retry")
        if remote_id:
            await self._stop_remote_workload(
                wl,
                pairs,
                str(remote_id),
                idempotency_key=cmd.idempotency_key,
                generation=cmd.generation,
                correlation_id=cmd.correlation_id,
            )
        await self._release_terminal(wl, leader_lease, _WS.CANCELLED, "workload.cancelled")

    async def _dispatch_checkpoint(self, cmd: _Cmd) -> None:
        wl, lease, cell = await self._workload_command_state(
            cmd, workload_states={_WS.CHECKPOINTING}, lease_states={_LS.ACTIVE, _LS.QUARANTINED}
        )
        hook = cmd.payload.get("hook")
        output_uri = cmd.payload.get("output_uri")
        if not isinstance(hook, str) or not hook or not wl.remote_id:
            raise RuntimeError("checkpoint command requires a hook and active remote workload")
        if output_uri is not None and not isinstance(output_uri, str):
            raise RuntimeError("checkpoint command output URI must be a string when set")
        agent = self._agent_factory(cell)
        req = _am.CheckpointRequest(mutation=self._mutation(cmd, lease.fencing_token), hook=hook, output_uri=output_uri)
        obs = await asyncio.to_thread(agent.checkpoint, cell.id, wl.remote_id, req)
        await self._wait_for_checkpoint(agent, cell.id, obs.remote_id, timeout_s=self.settings.checkpoint_grace_s)
        await self.service.transition_workload(
            self._principal,
            wl.id,
            _WS.RUNNING,
            action="workload.checkpoint_completed",
            checkpoint_uri=obs.checkpoint_uri,
            expected_generation=cmd.generation,
            expected_lease_id=lease.id,
            expected_state=_WS.CHECKPOINTING,
        )
