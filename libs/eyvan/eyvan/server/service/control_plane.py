# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Public control-plane service facade."""

from __future__ import annotations

import typing as tp

from eyvan.assistant_knowledge.security import DEFAULT_ALLOWED_GIT_HOSTS, DnsResolver
from eyvan.identity.inference_keys import InferenceKeySealer
from eyvan.server.service._control_plane import shared as _shared
from eyvan.server.service._control_plane.accounts import AccountsMixin
from eyvan.server.service._control_plane.artifact_admission import ArtifactAdmissionMixin
from eyvan.server.service._control_plane.artifact_collection import ArtifactCollectionMixin
from eyvan.server.service._control_plane.artifact_inventory import ArtifactInventoryMixin
from eyvan.server.service._control_plane.artifact_io import ArtifactIoMixin
from eyvan.server.service._control_plane.artifact_recovery import ArtifactRecoveryMixin
from eyvan.server.service._control_plane.assistant_conversations import AssistantConversationsMixin
from eyvan.server.service._control_plane.assistant_providers import AssistantProvidersMixin
from eyvan.server.service._control_plane.audit import AuditMixin
from eyvan.server.service._control_plane.callable_submission import CallableSubmissionMixin
from eyvan.server.service._control_plane.cells import CellsMixin
from eyvan.server.service._control_plane.child_submission import ChildSubmissionMixin
from eyvan.server.service._control_plane.estimates import EstimatesMixin
from eyvan.server.service._control_plane.events import EventsMixin
from eyvan.server.service._control_plane.expansion import ExpansionMixin
from eyvan.server.service._control_plane.federation import FederationMixin
from eyvan.server.service._control_plane.fleets import FleetsMixin
from eyvan.server.service._control_plane.governance import GovernanceMixin
from eyvan.server.service._control_plane.inference import (
    InferenceDeploymentDetailView as InferenceDeploymentDetailView,
)
from eyvan.server.service._control_plane.inference import (
    InferenceDeploymentsMixin,
)
from eyvan.server.service._control_plane.inference import (
    InferenceRoutingSnapshot as InferenceRoutingSnapshot,
)
from eyvan.server.service._control_plane.lease_settlement import LeaseSettlementMixin
from eyvan.server.service._control_plane.leases import LeasesMixin
from eyvan.server.service._control_plane.policies import PoliciesMixin
from eyvan.server.service._control_plane.reporting import ReportingMixin
from eyvan.server.service._control_plane.research import ResearchPlansMixin
from eyvan.server.service._control_plane.scheduling import SchedulingMixin
from eyvan.server.service._control_plane.services import ServicesMixin
from eyvan.server.service._control_plane.shared import (
    _QUEUE_TREND_MAX_EVENTS as _QUEUE_TREND_MAX_EVENTS,
)
from eyvan.server.service._control_plane.shared import (
    DEFAULT_ARTIFACT_GRACE_PERIOD_S as DEFAULT_ARTIFACT_GRACE_PERIOD_S,
)
from eyvan.server.service._control_plane.shared import (
    QUEUE_TREND_MAX_BUCKETS as QUEUE_TREND_MAX_BUCKETS,
)
from eyvan.server.service._control_plane.shared import (
    QUEUE_TREND_MAX_WINDOW_S as QUEUE_TREND_MAX_WINDOW_S,
)
from eyvan.server.service._control_plane.shared import (
    QUEUE_TREND_MIN_WINDOW_S as QUEUE_TREND_MIN_WINDOW_S,
)
from eyvan.server.service._control_plane.shared import (
    STUCK_CANCEL_AFTER_S as STUCK_CANCEL_AFTER_S,
)
from eyvan.server.service._control_plane.shared import (
    ArtifactCollection as ArtifactCollection,
)
from eyvan.server.service._control_plane.shared import (
    Authorizer,
    CallableProjectTrustPolicy,
    CarbonSource,
    ExpansionLimits,
    LeaseRecord,
    ManagedArtifactInventoryStore,
    ManagedArtifactVersionedStore,
    NoCarbonSource,
    Repository,
    RepositorySession,
    SchedulingService,
    WorkloadRecord,
)
from eyvan.server.service._control_plane.shared import (
    _capacity_apply_payload as _capacity_apply_payload,
)
from eyvan.server.service._control_plane.shared import (
    _flex_start_refusal as _flex_start_refusal,
)
from eyvan.server.service._control_plane.shared import (
    _multislice_refusal as _multislice_refusal,
)
from eyvan.server.service._control_plane.shared import (
    storage_scope as storage_scope,
)
from eyvan.server.service._control_plane.submission import SubmissionMixin
from eyvan.server.service._control_plane.team_requests import TeamRequestsMixin
from eyvan.server.service._control_plane.tenancy import TenancyMixin
from eyvan.server.service._control_plane.transactions import TransactionsMixin
from eyvan.server.service._control_plane.webhooks import WebhooksMixin
from eyvan.server.service._control_plane.workflows import WorkflowsMixin
from eyvan.server.service._control_plane.workload_lifecycle import WorkloadLifecycleMixin
from eyvan.server.service._control_plane.workload_settlement import WorkloadSettlementMixin
from eyvan.server.service._control_plane.workload_storage import WorkloadStorageMixin
from eyvan.server.service._workflow_helpers import RefResolverFn


class ControlPlaneService(
    AccountsMixin,
    AssistantProvidersMixin,
    AssistantConversationsMixin,
    ResearchPlansMixin,
    WorkflowsMixin,
    InferenceDeploymentsMixin,
    TeamRequestsMixin,
    GovernanceMixin,
    SchedulingMixin,
    SubmissionMixin,
    CallableSubmissionMixin,
    WorkloadStorageMixin,
    ExpansionMixin,
    WorkloadLifecycleMixin,
    WorkloadSettlementMixin,
    CellsMixin,
    FleetsMixin,
    LeasesMixin,
    WebhooksMixin,
    PoliciesMixin,
    TenancyMixin,
    ServicesMixin,
    ChildSubmissionMixin,
    EstimatesMixin,
    FederationMixin,
    EventsMixin,
    TransactionsMixin,
    LeaseSettlementMixin,
    ReportingMixin,
    ArtifactAdmissionMixin,
    ArtifactIoMixin,
    ArtifactRecoveryMixin,
    ArtifactInventoryMixin,
    ArtifactCollectionMixin,
    AuditMixin,
):
    """Own authorization, lifecycle validation, idempotency, and audit atomicity."""

    def __init__(
        self,
        repository: Repository,
        *,
        authorizer: Authorizer | None = None,
        callable_trust: CallableProjectTrustPolicy = CallableProjectTrustPolicy(),
        scheduler: SchedulingService | None = None,
        artifact_store: ManagedArtifactVersionedStore | None = None,
        inventory_store: ManagedArtifactInventoryStore | None = None,
        plane_id: str = "",
        carbon: CarbonSource | None = None,
        expansion_limits: ExpansionLimits = ExpansionLimits(),
        correlation_enabled: bool = False,
        governance_enabled: bool = False,
        ref_resolver: RefResolverFn | None = None,
        dns_resolver: DnsResolver | None = None,
        allowed_git_hosts: tp.Sequence[str] = DEFAULT_ALLOWED_GIT_HOSTS,
        inference_sealer: InferenceKeySealer | None = None,
    ):
        self.governance_enabled = governance_enabled
        self.correlation_enabled = correlation_enabled
        self.repository = repository
        self.authorizer = authorizer or Authorizer()
        self.callable_trust = callable_trust
        self.scheduler = scheduler
        self.artifact_store = artifact_store
        self.inventory_store = inventory_store
        self.plane_id = plane_id
        self.carbon = carbon or NoCarbonSource()
        self.expansion_limits = expansion_limits
        self.ref_resolver = ref_resolver
        self.dns_resolver = dns_resolver
        self.allowed_git_hosts = tuple(allowed_git_hosts)
        self.inference_sealer = inference_sealer

    @staticmethod
    async def _current_lease(tx: RepositorySession, workload: WorkloadRecord) -> LeaseRecord | None:
        leases = await ControlPlaneService._current_leases(tx, workload)
        return leases[0] if leases else None


def __getattr__(name: str) -> tp.Any:
    if hasattr(_shared, name):
        return getattr(_shared, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
