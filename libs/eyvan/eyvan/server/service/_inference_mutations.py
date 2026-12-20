# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""State transitions and audit writes shared by direct and reviewed deployments."""

from __future__ import annotations

import typing as tp
from datetime import datetime, timedelta

from eyvan import records as rec
from eyvan.server.persistence.base import RepositorySession
from eyvan.server.service import _inference_helpers as _ih
from eyvan.server.service._control_plane import shared as _sh

_DS = rec.InferenceDeploymentState


def _pause_target(dep: rec.InferenceDeploymentRecord, paused: bool) -> rec.InferenceDeploymentState:
    return _DS.PAUSED if paused else (_DS.SCALED_TO_ZERO if dep.desired_replicas == 0 else _DS.ACTIVE)


def _inf_bump_ts(prev: datetime, now: datetime | None = None) -> datetime:
    return max(now or _sh.utcnow(), prev + timedelta(microseconds=1))


async def _inf_audit(
    tx: RepositorySession, actor: str, dep: rec.InferenceDeploymentRecord, action: str, **kw: tp.Any
) -> None:
    await tx.append_event(_ih.inference_audit_event(actor=actor, deployment=dep, action=action, **kw))


async def _inf_save_and_audit(
    tx: RepositorySession,
    cur: rec.InferenceDeploymentRecord,
    updates: dict[str, tp.Any],
    actor: str,
    action: str,
    *,
    with_states: bool = True,
    payload: tp.Mapping[str, tp.Any] | None = None,
) -> tuple[rec.InferenceDeploymentRecord, datetime]:
    now = _inf_bump_ts(cur.updated_at)
    updated = cur.model_copy(update={**updates, "updated_at": now})
    await tx.put_inference_deployment(updated)
    state_kw = {"previous_state": cur.state.value, "new_state": updated.state.value} if with_states else {}
    await _inf_audit(tx, actor, updated, action, payload=payload, **state_kw)
    return updated, now
