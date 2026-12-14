# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fenced single-host capacity driver backed by ``google-colab-cli`` (``colab``)."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import typing as tp
from datetime import datetime
from pathlib import Path

from eyvan._internal.compat import UTC
from eyvan._internal.json_types import JsonObject, JsonValue
from eyvan.capacity import CapacityStatus
from eyvan.capacity.drivers._common import FencedCapacityDriverBase, absent_observation, status_observation
from eyvan.capacity.drivers.base import (
    CapacityProviderFailureCode,
    CellCapabilities,
    CellObservation,
    MutationContext,
)
from eyvan.capacity.fleet_state import FleetCellRecord, FleetStateStore
from eyvan.capacity.providers.colab.cli import (
    COLAB_AUTH_MODES,
    ColabAccelerator,
    ColabAuthMode,
    ColabCliRuntime,
    format_colab_endpoint,
    normalize_colab_accelerator,
    validate_colab_session_name,
)

logger = logging.getLogger(__name__)
_SAFE_SESSION_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_UNSET_ENDPOINT: tp.Final[object] = object()


def _session_name_for(cell_id: str, provider_generation: int) -> str:
    """Build a deterministic, option-safe Colab session name <= 64 chars."""

    cleaned = _SAFE_SESSION_CHARS.sub("-", cell_id).strip("._-") or "cell"
    digest = hashlib.sha256(cell_id.encode("utf-8")).hexdigest()[:8]
    suffix = f"-g{provider_generation}-{digest}"
    prefix_budget = max(1, 64 - len("eyv-") - len(suffix))
    body = cleaned[:prefix_budget].rstrip("._-") or "cell"
    return validate_colab_session_name(f"eyv-{body}{suffix}")


def _default_colab_state_dir() -> Path:
    if agent_state := os.getenv("EYVAN_AGENT_STATE_DIR"):
        return Path(agent_state).expanduser() / "colab"
    return Path.home() / ".local" / "state" / "eyvan" / "colab"


class ColabCapacityDriver(FencedCapacityDriverBase):
    """Manage single-host Google Colab runtimes as fenced Eyvan capacity cells."""

    provider_name = "colab"
    execution_backend = "colab-cli"
    accelerator_types = tuple(item.value for item in ColabAccelerator)
    capacity_classes = ("spot", "on-demand")

    def __init__(
        self,
        state: FleetStateStore | None = None,
        *,
        runtime: ColabCliRuntime | None = None,
        colab_bin: str | None = None,
        auth: ColabAuthMode = "oauth2",
        state_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        super().__init__(state)
        self._runtime = (
            runtime
            if runtime is not None
            else ColabCliRuntime(
                colab_bin=colab_bin,
                auth=auth,
                state_dir=state_dir if state_dir is not None else _default_colab_state_dir(),
            )
        )

    def _runtime_for(
        self,
        *,
        auth: str | None = None,
        colab_bin: str | None = None,
        state_dir: str | None = None,
    ) -> ColabCliRuntime:
        resolved_auth: ColabAuthMode = self._runtime.auth
        if auth is not None:
            if auth not in COLAB_AUTH_MODES:
                raise ValueError(f"colab provider option 'auth' must be one of {', '.join(COLAB_AUTH_MODES)}")
            resolved_auth = tp.cast(ColabAuthMode, auth)
        resolved_bin = colab_bin if colab_bin is not None else self._runtime._explicit_bin
        resolved_dir = Path(state_dir) if state_dir is not None else self._runtime.state_dir
        if (
            resolved_auth == self._runtime.auth
            and resolved_bin == self._runtime._explicit_bin
            and resolved_dir == self._runtime.state_dir
        ):
            return self._runtime
        return ColabCliRuntime(
            colab_bin=resolved_bin,
            auth=resolved_auth,
            state_dir=resolved_dir,
            runner=self._runtime._runner,
            default_timeout_s=self._runtime.default_timeout_s,
        )

    def _runtime_for_record(self, record: FleetCellRecord) -> ColabCliRuntime:
        raw_auth = record.metadata.get("colab_auth")
        raw_bin = record.metadata.get("colab_bin")
        raw_dir = record.metadata.get("colab_state_dir")
        return self._runtime_for(
            auth=raw_auth if isinstance(raw_auth, str) and raw_auth in COLAB_AUTH_MODES else None,
            colab_bin=raw_bin if isinstance(raw_bin, str) and raw_bin.strip() else None,
            state_dir=raw_dir if isinstance(raw_dir, str) and raw_dir.strip() else None,
        )

    def capabilities(self) -> CellCapabilities:
        return CellCapabilities(
            provider=self.provider_name,
            executor=self.execution_backend,
            accelerator_types=self.accelerator_types,
            capacity_classes=self.capacity_classes,
            capacity_backends=("colab",),
            supports_checkpoint=True,
            supports_callables=True,
            supports_exec=False,
            max_gang_replicas=1,
            resource_enforcement="provider",
        )

    def _observation(
        self,
        record: FleetCellRecord,
        *,
        state: CapacityStatus | None = None,
        endpoint: str | None | object = _UNSET_ENDPOINT,
        detail: str = "",
        failure_code: CapacityProviderFailureCode | None = None,
    ) -> CellObservation:
        resolved_state = record.state if state is None else state
        resolved_endpoint: str | None = (
            record.execution_endpoint if endpoint is _UNSET_ENDPOINT else tp.cast(str | None, endpoint)
        )
        metadata: JsonObject = self._base_metadata(record)
        return CellObservation(
            cell_id=record.name,
            state=resolved_state,
            generation=record.generation,
            execution_endpoint=resolved_endpoint,
            detail=detail,
            observed_at=datetime.now(UTC),
            runtime_process_count=1 if resolved_state is CapacityStatus.HEALTHY else 0,
            failure_code=failure_code,
            metadata=metadata,
        )

    def _validate_desired(self, desired: tp.Mapping[str, JsonValue]) -> tuple[str, str, str, str, str | None]:
        cap_class = self._validate_contract(desired, normalize_backend=True)
        raw_accel = self._required_string(desired, "accelerator_type")
        canonical_accel, accel_kind = normalize_colab_accelerator(raw_accel)
        region = self._optional_string(desired, "region") or "colab"
        zone = self._optional_string(desired, "zone")
        return canonical_accel, accel_kind, cap_class, region, zone

    def _provision_session(
        self,
        rt: ColabCliRuntime,
        *,
        cell_id: str,
        provider_generation: int,
        accelerator: str,
        gcp_auth: bool,
    ) -> str:
        session = _session_name_for(cell_id, provider_generation)
        rt.new_session(session, accelerator=accelerator)
        if gcp_auth:
            try:
                rt.auth_gcp(session)
            except BaseException:
                try:
                    rt.stop_session(session, missing_ok=True)
                except Exception:
                    logger.debug("cleanup stop failed for Colab session %r", session, exc_info=True)
                raise
        return session

    def apply_capacity(
        self, cell_id: str, desired: tp.Mapping[str, JsonValue], context: MutationContext
    ) -> CellObservation:
        canonical_accel, accel_kind, capacity_class, region, zone = self._validate_desired(desired)
        project = self._optional_string(desired, "project")
        agent_endpoint = self._optional_string(desired, "agent_endpoint")
        options = self._options(desired)

        raw_auth = options.get("auth")
        if raw_auth is not None and not isinstance(raw_auth, str):
            raise ValueError("colab provider option 'auth' must be a string")
        raw_bin = options.get("colab_bin")
        if raw_bin is not None and (not isinstance(raw_bin, str) or not raw_bin.strip()):
            raise ValueError("colab provider option 'colab_bin' must be a non-empty string")
        raw_state_dir = options.get("state_dir")
        if raw_state_dir is not None and (not isinstance(raw_state_dir, str) or not raw_state_dir.strip()):
            raise ValueError("colab provider option 'state_dir' must be a non-empty string")
        gcp_auth = bool(options.get("gcp_auth", False))
        rt = self._runtime_for(
            auth=raw_auth.strip() if isinstance(raw_auth, str) else None,
            colab_bin=raw_bin.strip() if isinstance(raw_bin, str) else None,
            state_dir=raw_state_dir.strip() if isinstance(raw_state_dir, str) else None,
        )

        with self._exclusive_lease(cell_id, "colab apply_capacity"):
            existing = self.state.get(cell_id)
            if existing is not None:
                if not self._accept_mutation(existing, context):
                    return self._observation(existing)
                existing_session = existing.metadata.get("colab_session")
                if (
                    existing.state is CapacityStatus.HEALTHY
                    and isinstance(existing_session, str)
                    and existing_session.strip()
                    and existing.accelerator_type == canonical_accel
                ):
                    alive, _, _ = rt.probe_session(existing_session.strip())
                    if alive:

                        def keep_existing(record: FleetCellRecord) -> None:
                            record.project = project
                            record.zone = zone
                            record.capacity_class = capacity_class
                            record.desired_state = "up"
                            record.state = CapacityStatus.HEALTHY
                            record.metadata["region"] = region
                            self._stamp(record, context)

                        return self._observation(self._mutate_or_create_locked(cell_id, keep_existing, context))

            next_gen = (existing.provider_generation if existing is not None else 0) + 1
            session = self._provision_session(
                rt,
                cell_id=cell_id,
                provider_generation=next_gen,
                accelerator=canonical_accel,
                gcp_auth=gcp_auth,
            )
            endpoint = format_colab_endpoint(session)

            def mutate(record: FleetCellRecord) -> None:
                if not self._accept_mutation(record, context):
                    return
                record.project = project
                record.zone = zone
                record.accelerator_type = canonical_accel
                record.capacity_class = capacity_class
                record.desired_state = "up"
                record.state = CapacityStatus.HEALTHY
                record.execution_endpoint = endpoint
                record.provider_generation = next_gen
                record.metadata.update(
                    {
                        "capacity_backend": self.provider_name,
                        "region": region,
                        "colab_session": session,
                        "colab_accelerator_kind": accel_kind,
                        "colab_auth": rt.auth,
                        "colab_state_dir": str(rt.state_dir),
                        "colab_gcp_auth": gcp_auth,
                    }
                )
                if rt._explicit_bin is not None:
                    record.metadata["colab_bin"] = rt._explicit_bin
                else:
                    record.metadata.pop("colab_bin", None)
                if agent_endpoint is None:
                    record.metadata.pop("agent_endpoint", None)
                else:
                    record.metadata["agent_endpoint"] = agent_endpoint
                self._stamp(record, context)

            try:
                saved = self._mutate_or_create_locked(cell_id, mutate, context)
            except BaseException:
                try:
                    rt.stop_session(session, missing_ok=True)
                except Exception:
                    logger.debug("rollback stop failed for Colab session %r", session, exc_info=True)
                raise
            return self._observation(saved)

    def observe(self, cell_id: str) -> CellObservation:
        record = self.state.get(cell_id)
        if record is None:
            return absent_observation(cell_id)
        if record.state in {CapacityStatus.RELEASED, CapacityStatus.DRAINING, CapacityStatus.ABSENT}:
            return self._observation(record)
        session = record.metadata.get("colab_session")
        if not isinstance(session, str) or not session.strip():
            return self._observation(
                record,
                state=CapacityStatus.NEEDS_RECREATE,
                endpoint=None,
                detail="Colab cell record is missing its session identifier",
                failure_code=CapacityProviderFailureCode.PREEMPTED,
            )
        rt = self._runtime_for_record(record)
        alive, code, detail = rt.probe_session(session.strip())
        if alive:
            return self._observation(
                record,
                state=CapacityStatus.HEALTHY,
                endpoint=format_colab_endpoint(session.strip()),
                detail=detail,
            )
        if code is CapacityProviderFailureCode.PREEMPTED:
            return self._observation(
                record,
                state=CapacityStatus.NEEDS_RECREATE,
                endpoint=None,
                detail=detail,
                failure_code=CapacityProviderFailureCode.PREEMPTED,
            )
        return self._observation(
            record,
            state=CapacityStatus.UNAVAILABLE,
            endpoint=record.execution_endpoint,
            detail=detail,
            failure_code=code,
        )

    def reconcile(self, cell_id: str, context: MutationContext) -> CellObservation:
        with self._exclusive_lease(cell_id, "colab reconcile"):
            existing = self.state.get(cell_id)
            if existing is None:
                return absent_observation(cell_id)
            if not self._accept_mutation(existing, context):
                return self._observation(existing)
            if existing.desired_state != "up" or existing.state in {CapacityStatus.DRAINING, CapacityStatus.RELEASED}:
                return self._observation(existing)

            rt = self._runtime_for_record(existing)
            session = existing.metadata.get("colab_session")
            alive = False
            if isinstance(session, str) and session.strip():
                alive, _, _ = rt.probe_session(session.strip())

            new_session: str | None = None
            next_gen = existing.provider_generation
            if not alive:
                next_gen = existing.provider_generation + 1
                accel = existing.accelerator_type or ColabAccelerator.T4.value
                gcp_auth = bool(existing.metadata.get("colab_gcp_auth", False))
                new_session = self._provision_session(
                    rt,
                    cell_id=cell_id,
                    provider_generation=next_gen,
                    accelerator=accel,
                    gcp_auth=gcp_auth,
                )

            def mutate(record: FleetCellRecord) -> None:
                if not self._accept_mutation(record, context):
                    return
                record.desired_state = "up"
                record.state = CapacityStatus.HEALTHY
                if new_session is not None:
                    record.provider_generation = next_gen
                    record.execution_endpoint = format_colab_endpoint(new_session)
                    record.metadata["colab_session"] = new_session
                self._stamp(record, context)

            try:
                saved = self._mutate_locked(cell_id, mutate, context)
            except BaseException:
                if new_session is not None:
                    try:
                        rt.stop_session(new_session, missing_ok=True)
                    except Exception:
                        logger.debug("reconcile rollback stop failed for %r", new_session, exc_info=True)
                raise
            return absent_observation(cell_id) if saved is None else self._observation(saved)

    def drain(self, cell_id: str, context: MutationContext) -> CellObservation:
        record = self._fenced_drain(cell_id, context)
        return (
            status_observation(cell_id, CapacityStatus.DRAINING, context.generation)
            if record is None
            else self._observation(record)
        )

    def release(self, cell_id: str, context: MutationContext) -> CellObservation:
        def _stop_owned(record: FleetCellRecord) -> None:
            session = record.metadata.get("colab_session")
            if isinstance(session, str) and session.strip():
                self._runtime_for_record(record).stop_session(session.strip(), missing_ok=True)

        return self._fenced_tombstone(
            cell_id,
            context,
            release_label="colab release",
            on_owned=_stop_owned,
        )


__all__ = ("ColabCapacityDriver",)
