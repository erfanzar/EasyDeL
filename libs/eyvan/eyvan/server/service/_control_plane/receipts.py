# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read-only reconciliation of supported writes using the original transactional bindings."""

from __future__ import annotations

from collections.abc import Sequence

from eyvan import records as rec
from eyvan.server.service import deployment_review
from eyvan.server.service._control_plane import shared as s

_WORKLOAD_OPERATIONS = {
    "submit_workload": "workload.submit",
    "cancel_workload": "workload.cancel",
    "checkpoint_workload": "workload.checkpoint",
    "retry_workload": "workload.retry",
    "reprioritize_workload": "workload.reprioritize",
}
_WORKFLOWS = ("launch_workflow", "start_evaluation")
_DEPLOYMENTS = ("create_deployment", "apply_deployment_change")
RECEIPT_OPERATIONS = (*_WORKLOAD_OPERATIONS, *_WORKFLOWS, *_DEPLOYMENTS, "watch_workload", "request_reclaim")


class OperationReceiptsMixin:
    """A receipt proves admission, not successful execution or permission to write again."""

    async def get_operation_receipt(
        self,
        principal: rec.Principal,
        *,
        operation: str,
        idempotency_key: str,
        scope: tuple[str, str] | None,
        credential_grants: Sequence[rec.RoleGrant],
    ) -> dict[str, object]:
        if operation not in RECEIPT_OPERATIONS:
            raise s.InputError("This operation does not support receipt lookup")
        key = s._validate_idempotency_key(idempotency_key)
        async with self._read_session() as tx:
            actor = await deployment_review.live_principal(tx, principal, credential_grants)
            if operation == "request_reclaim":
                target = await self._reclaim_operation_target(tx, actor, key)
            elif scope is None:
                raise s.InputError("Select one organization and project for this receipt")
            else:
                # Team submitters have status access to their own submissions only, never to project history.
                if operation == "submit_workload" and self.governance_enabled:
                    self._auth(actor, rec.Permission.SUBMIT, *scope)
                else:
                    self._auth(actor, rec.Permission.READ, *scope)
                if operation in _WORKLOAD_OPERATIONS:
                    target = await self._workload_operation_target(tx, actor, scope, operation, key)
                elif operation in _WORKFLOWS:
                    target = await self._workflow_operation_target(tx, actor, *scope, operation, key)
                elif operation in _DEPLOYMENTS:
                    target = await self._deployment_operation_target(tx, actor, *scope, operation, key)
                else:
                    target = await self._watch_operation_target(tx, actor, *scope, key)
            # A grant may expire while resolving the current target. Never return an earlier projection
            # under a smaller set of grants; a new request can re-evaluate the remaining permissions.
            if actor != await deployment_review.live_principal(tx, actor, credential_grants):
                raise s.AuthorizationError("Access changed during receipt lookup")
            if target is None:
                return {"operation": operation, "status": "not_found_or_expired"}
            return {"operation": operation, "status": "committed", **target}

    @staticmethod
    async def _workload_operation_target(
        tx: s.RepositorySession, actor: rec.Principal, scope: tuple[str, str], operation: str, key: str
    ) -> dict[str, object] | None:
        record = await tx.get_idempotency(s.storage_scope(*scope), _WORKLOAD_OPERATIONS[operation], key)
        if record is None or record.resource_type != "workload":
            return None
        workload = await tx.get_workload(record.resource_id)
        if workload is None or (workload.org_id, workload.project_id) != scope:
            return None
        subject = workload.created_by if operation == "submit_workload" else record.request_subject
        if subject != actor.subject:
            return None
        return {"workload_id": workload.id, "state": workload.state.value}
