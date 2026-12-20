# Copyright (C) 2026 Erfan Zare Chavoshi
# This file is part of Eyvan.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Public control-plane service facade."""

# ruff: noqa: F401
from __future__ import annotations

import typing as tp

from eyvan.assistant_knowledge.security import DEFAULT_ALLOWED_GIT_HOSTS, DnsResolver
from eyvan.domain.precision import PrecisionMatrix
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
from eyvan.server.service._control_plane.evaluations import EvaluationsMixin
from eyvan.server.service._control_plane.events import EventsMixin
from eyvan.server.service._control_plane.expansion import ExpansionMixin
from eyvan.server.service._control_plane.federation import FederationMixin
from eyvan.server.service._control_plane.fleets import FleetsMixin
from eyvan.server.service._control_plane.governance import GovernanceMixin
from eyvan.server.service._control_plane.inference import (
    InferenceDeploymentDetailView,
    InferenceDeploymentsMixin,
    InferenceRoutingSnapshot,
)
from eyvan.server.service._control_plane.lease_settlement import LeaseSettlementMixin
from eyvan.server.service._control_plane.leases import LeasesMixin
from eyvan.server.service._control_plane.local_grants import LocalGrantsMixin
from eyvan.server.service._control_plane.policies import PoliciesMixin
from eyvan.server.service._control_plane.receipts import OperationReceiptsMixin
from eyvan.server.service._control_plane.reporting import ReportingMixin
from eyvan.server.service._control_plane.research import ResearchPlansMixin
from eyvan.server.service._control_plane.reservations import ReservationsMixin
from eyvan.server.service._control_plane.reviewed_deployments import ReviewedDeploymentsMixin
from eyvan.server.service._control_plane.scheduling import SchedulingMixin
from eyvan.server.service._control_plane.services import ServicesMixin
from eyvan.server.service._control_plane.shared import (
    _QUEUE_TREND_MAX_EVENTS,
    DEFAULT_ARTIFACT_GRACE_PERIOD_S,
    QUEUE_TREND_MAX_BUCKETS,
    QUEUE_TREND_MAX_WINDOW_S,
    QUEUE_TREND_MIN_WINDOW_S,
    STUCK_CANCEL_AFTER_S,
    ArtifactCollection,
    Authorizer,
    CallableProjectTrustPolicy,
    CarbonSource,
    ExpansionLimits,
    ManagedArtifactInventoryStore,
    ManagedArtifactVersionedStore,
    NoCarbonSource,
    Repository,
    SchedulingService,
    _capacity_apply_payload,
    _flex_start_refusal,
    _multislice_refusal,
    storage_scope,
)
from eyvan.server.service._control_plane.submission import SubmissionMixin
from eyvan.server.service._control_plane.team_requests import TeamRequestsMixin
from eyvan.server.service._control_plane.tenancy import TenancyMixin
from eyvan.server.service._control_plane.transactions import TransactionsMixin
from eyvan.server.service._control_plane.watches import WatchesMixin
from eyvan.server.service._control_plane.webhooks import WebhooksMixin
from eyvan.server.service._control_plane.workflows import WorkflowsMixin
from eyvan.server.service._control_plane.workload_lifecycle import WorkloadLifecycleMixin
from eyvan.server.service._control_plane.workload_settlement import WorkloadSettlementMixin
from eyvan.server.service._control_plane.workload_storage import WorkloadStorageMixin
from eyvan.server.service._workflow_helpers import RefResolverFn
from eyvan.server.service.reservation_calendar import ReleaseProof

if tp.TYPE_CHECKING:
    from eyvan.capacity.automatic import AutomaticCapacity


class ControlPlaneService(
    AccountsMixin,
    AssistantProvidersMixin,
    AssistantConversationsMixin,
    ResearchPlansMixin,
    WorkflowsMixin,
    EvaluationsMixin,
    InferenceDeploymentsMixin,
    ReviewedDeploymentsMixin,
    TeamRequestsMixin,
    LocalGrantsMixin,
    ReservationsMixin,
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
    WatchesMixin,
    OperationReceiptsMixin,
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
        reservations_enabled: bool = False,
        automatic_capacity: AutomaticCapacity | None = None,
        backfill_proof: ReleaseProof | None = None,
        research_controller_enabled: bool = True,
        default_reclaim_grace_s: int = 600,
        training_handoff_enabled: bool = False,
        precision_matrix: PrecisionMatrix | None = None,
        approved_evaluation_endpoints: frozenset[tuple[str, str, str, str]] = frozenset(),
        ref_resolver: RefResolverFn | None = None,
        dns_resolver: DnsResolver | None = None,
        allowed_git_hosts: tp.Sequence[str] = DEFAULT_ALLOWED_GIT_HOSTS,
        inference_sealer: InferenceKeySealer | None = None,
    ):
        self.governance_enabled = governance_enabled
        self.reservations_enabled = reservations_enabled
        self.automatic_capacity = automatic_capacity
        self.backfill_proof = backfill_proof
        self.research_controller_enabled = research_controller_enabled
        self.training_handoff_enabled = training_handoff_enabled
        self.precision_matrix = precision_matrix if precision_matrix is not None else PrecisionMatrix()
        self.approved_evaluation_endpoints = approved_evaluation_endpoints
        self.default_reclaim_grace_s = default_reclaim_grace_s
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


def __getattr__(name: str) -> tp.Any:
    if hasattr(_shared, name):
        return getattr(_shared, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
