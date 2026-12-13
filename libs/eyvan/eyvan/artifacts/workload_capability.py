# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generation-pinned capabilities allowing a running workload to submit children."""

from __future__ import annotations

from dataclasses import dataclass

from eyvan.artifacts._capability_tokens import InvalidCapabilityToken, KeyringTokenSigner, require_int

WORKLOAD_TOKEN_VERSION = "eyvw1"
SUBMIT_CHILDREN = "submit_children"


class InvalidWorkloadToken(InvalidCapabilityToken):
    """Raised when a workload capability token is unusable for the request."""


@dataclass(frozen=True, slots=True)
class WorkloadTokenClaims:
    """Verified claims carried by a child-submission capability."""

    workload_id: str
    org_id: str
    project_id: str
    generation: int
    action: str
    issued_at: int


class WorkloadCapabilitySigner(KeyringTokenSigner):
    """Issue and verify non-expiring, generation-pinned child-submission capabilities."""

    _VERSION = WORKLOAD_TOKEN_VERSION
    _SECRET_NAME = "workload capability secret"
    _EMPTY_MATERIALS_MESSAGE = "workload capability signer has no verifiable signing material"
    _CLAIM_KEYS = frozenset(WorkloadTokenClaims.__dataclass_fields__) | {"expires_at", "version"}
    _CLAIM_VERSION = 1
    _ACTION = SUBMIT_CHILDREN
    _ACTION_DESC = "child submission"
    _LABEL = "workload capability"
    _CLAIM_ERROR = InvalidWorkloadToken

    def issue(self, *, workload_id: str, org_id: str, project_id: str, generation: int) -> str:
        """Mint a capability bound to one workload at one generation."""
        if not all((workload_id, org_id, project_id)):
            raise ValueError("a workload capability requires a workload, organization, and project")
        require_int(generation, "a workload capability requires a positive generation")
        claims: dict[str, object] = {
            "action": SUBMIT_CHILDREN,
            "expires_at": None,
            "generation": generation,
            "version": 1,
        }
        claims.update(
            {"issued_at": int(self._clock()), "org_id": org_id, "project_id": project_id, "workload_id": workload_id}
        )
        return self._sign_claims(claims)

    def verify(self, token: str, *, workload_id: str, generation: int) -> WorkloadTokenClaims:
        """Verify authenticity, exact claims, workload identity, and live generation."""
        claims = self._verify_scoped(token, workload_id)
        if claims.get("expires_at") is not None:
            raise InvalidWorkloadToken("workload capabilities do not expire")
        if claims.get("generation") != generation:
            raise InvalidWorkloadToken("workload capability was issued for a superseded attempt")
        org_id = claims.get("org_id")
        project_id = claims.get("project_id")
        if not isinstance(org_id, str) or not isinstance(project_id, str):
            raise InvalidWorkloadToken("workload capability has an invalid scope")
        msg = "workload capability has an invalid issuance"
        issued_at = require_int(claims.get("issued_at"), msg, minimum=None, error_cls=InvalidWorkloadToken)
        claimed_gen = require_int(claims.get("generation"), msg, minimum=None, error_cls=InvalidWorkloadToken)
        return WorkloadTokenClaims(workload_id, org_id, project_id, claimed_gen, SUBMIT_CHILDREN, issued_at)


__all__ = (
    "SUBMIT_CHILDREN",
    "WORKLOAD_TOKEN_VERSION",
    "InvalidWorkloadToken",
    "WorkloadCapabilitySigner",
    "WorkloadTokenClaims",
)
