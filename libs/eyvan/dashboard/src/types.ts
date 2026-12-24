// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// ---- Common & Scope ----

export type OrgScope = { org_id: string; project_id: string };
export type NullableOrgScope = { org_id: string | null; project_id: string | null };
export type CamelScope = { orgId: string; projectId: string };
export type Timestamps = { created_at: string; updated_at: string };
export type PageOptions = { limit?: number; offset?: number };
export type CapacityClass = "reserved" | "on_demand" | "spot";
export type StrMap = Record<string, string>;
export type AnyMap = Record<string, unknown>;

export type PriorityBand = "production" | "interactive" | "batch";
export type Severity = "info" | "success" | "warning" | "critical";

export type WatchDeliveryAction = "mute" | "unmute" | "retry";
export interface WorkloadWatch {
  watch_id: string;
  workload_id: string;
  destination_id: string;
  event_types: string[];
  source_sequence: number;
  attempt: number;
  expires_at: string;
  active: boolean;
  replayed: boolean;
  delivery: {
    status: "inbox" | "ready" | "retrying" | "muted" | "dead_letter" | "sending" | "stopped";
    attempts: number;
    next_attempt_at: string | null;
    last_error: string | null;
    delivered_sequence: number;
  };
}
export interface WatchPage {
  watches: WorkloadWatch[];
  destination_ids: string[];
  next_cursor: string | null;
}
export interface WatchAlert {
  alert_id: string;
  sequence: number;
  action: string;
  signals: string[];
  restore_confirmed?: boolean;
  timestamp: string;
  attempt: number | null;
  state: string | null;
  acknowledged: boolean;
}
export interface WatchAlertPage {
  watch_id: string;
  workload_id: string;
  alerts: WatchAlert[];
  next_cursor: string | null;
  resume_cursor: string;
}

export type SessionPermission =
  | "read"
  | "submit"
  | "operate"
  | "manage_project"
  | "manage_own_capacity"
  | "manage_fleet";

export interface EffectiveProjectScope extends CamelScope {
  displayName: string;
  registered: boolean;
  enabled: boolean;
  acceptsNewWork: boolean;
  roles: string[];
  permissions: SessionPermission[];
}
export interface SessionAuthority {
  subject: string;
  displayName?: string;
  globalPermissions: SessionPermission[];
  scopes: EffectiveProjectScope[];
}
export interface AuditEvent {
  id: string;
  sequence?: number;
  timestamp: string;
  action: string;
  actor: string;
  target: string;
  category: "workload" | "capacity" | "policy" | "budget" | "system";
  severity: Severity;
  detail: string;
  requestId?: string;
}

export type ControlPlaneHealth = { status: string; service: string };
/** What the last refresh showed: the plane answered with a server error, or did not answer at all. */
export type ControlPlaneFault = "degraded" | "unreachable";
export type StorageRegionalBucket = { bucket: string; uri: string; location: string };
export type StorageMonitoringBucket = StorageRegionalBucket & { prefix: string };
export type StorageGcpContext = { on_gcp: boolean; source: string } & Record<
  "project" | "zone" | "region" | "accelerator_type",
  string | null
>;
export interface StorageStatus {
  configured: boolean;
  auto_create: boolean;
  config_path: string;
  project: string | null;
  monitoring: StorageMonitoringBucket | null;
  regional: Record<string, StorageRegionalBucket>;
  context: StorageGcpContext;
}
export interface StorageMonitoringUpdateInput {
  bucket?: string;
  location?: string;
  prefix?: string;
}
export interface StorageConfigUpdateInput {
  project?: string | null;
  clear_project?: boolean;
  auto_create?: boolean;
  monitoring?: StorageMonitoringUpdateInput | null;
  clear_monitoring?: boolean;
  regional?: Record<string, string>;
  remove_regions?: string[];
  replace_regional?: boolean;
}
export type StorageRegionCheckInput = { uri: string; region?: string; strict?: boolean; allowed_buckets?: string[] };
export interface StorageRegionCheckResult {
  uri: string;
  bucket: string;
  host_region: string;
  bucket_location: string | null;
  location_type: string | null;
  allowed: boolean;
  allowlisted: boolean;
  reason: string;
}

export type WebhookCreateInput = { url: string; secret: string; entity_types?: string[]; actions?: string[] };
export interface WebhookSubscription extends OrgScope, Partial<Timestamps> {
  id: string;
  url: string;
  secret?: string;
  entity_types: string[];
  actions: string[];
  enabled?: boolean;
}
export type WebhookTestResult = { delivered: boolean; error: string | null };
/** `free_cells` is keyed by workers per cell. `waiting` covers this project only, and is null without read access. */
export interface CapacityAvailability {
  observed_at: string;
  pools: Array<{ pool: string; free_cells: Record<number, number> }>;
  waiting: Array<{ fleet: string; accelerator_type: string; workloads: number }> | null;
}
export interface ManagedArtifact extends OrgScope, Timestamps {
  uri: string;
  kind: string;
  state: string;
  record_generation: number;
  size_bytes: number;
  sha256: string | null;
  object_version: string | null;
  quarantine_reason?: string | null;
}

export interface ProjectRecord extends Partial<Timestamps> {
  org_id: string;
  id: string;
  display_name: string;
  owner: string;
  labels?: Record<string, string>;
  enabled: boolean;
  created_by?: string;
}
export interface ProjectRegisterInput extends CamelScope {
  displayName: string;
  owner: string;
  enabled?: boolean;
  labels?: Record<string, string>;
}
export interface DurableRoleGrant {
  subject: string;
  grant: NullableOrgScope & { role: string };
  expires_at?: string | null;
  reason?: string;
  granted_by?: string;
  granted_at?: string;
}
export type RoleGrantRevokeInput = { subject: string; role: string; orgId?: string; projectId?: string };
export type RoleGrantIssueInput = Pick<RoleGrantRevokeInput, "subject" | "role"> & {
  orgId?: string | null;
  projectId?: string | null;
  reason?: string;
};

// ---- Governance, Budgets & Policies ----

export type TeamTier = "admin" | "trusted" | "user";
export type ReclaimPolicy = "requeue" | "stop";
export type CrossRegionTransferPolicy = "allow" | "warn" | "ban";

export interface LocalGrantSpec extends OrgScope {
  subject: string;
  fleet: string;
  shape: string;
  reason: string;
  starts_at: string;
  expires_at: string;
  tpu_quota_delta: number;
  priority_ceiling: number | null;
}
export interface LocalGrant extends LocalGrantSpec {
  id: string;
  issuer: string;
  created_at: string;
  revoked_at: string | null;
  revoked_by: string | null;
  revision: number;
}
export type LocalGrantResult = { grant: LocalGrant; replayed: boolean };

export interface TeamUserRules
  extends Record<
    "approval_tpu_threshold" | "guaranteed_tpu_units" | "max_tpu_units" | "max_cpu_units" | "max_gpu_units",
    number | null
  > {
  allowed_fleets: string[] | null;
  can_borrow?: boolean | null;
}
export interface TeamUser extends Record<"subject" | "email" | "display_name" | "created_at" | "created_by", string> {
  disabled: boolean;
  rules?: TeamUserRules;
  tier?: TeamTier;
  trusted?: boolean;
  can_borrow?: boolean | null;
}
export interface TeamCapacitySnapshot
  extends Pick<TeamUserRules, "guaranteed_tpu_units" | "max_tpu_units" | "approval_tpu_threshold"> {
  scope: "account";
  active_tpu_units: number;
  active_tpu_by_priority: Partial<Record<PriorityBand, number>>;
  borrowed_tpu_units: number;
  remaining_guarantee_tpu_units: number;
  tpu_units_in_use_or_queued: number;
  cap_headroom_tpu_units: number | null;
  can_borrow: boolean;
  approval_exempt: boolean;
}

export type ReclaimTarget = { tpu_units: number; required_accelerator_type?: string };
export type ReclaimRequest = ReclaimTarget & { preview_id: string };

// Only account-level fields belong here, even when the caller can manage the fleet.
export interface ReclaimPreview {
  allowed: boolean;
  issued: boolean;
  choices: ("wait" | "request_reclaim")[];
  preview_id: string | null;
  remaining_guarantee_tpu_units: number;
  freed_tpu_units: number;
  checkpoint_ready: boolean;
  can_requeue: boolean;
  grace_seconds_min: number | null;
  grace_seconds_max: number | null;
}

export interface ReclaimReceipt {
  allowed: boolean;
  issued: boolean;
  replayed: boolean;
  preview_id: string;
  idempotency_key: string;
  receipt_id: string;
  deadline_at: string;
}

export interface GovernanceUserSummary
  extends Pick<TeamUserRules, "guaranteed_tpu_units" | "max_tpu_units" | "can_borrow"> {
  subject: string;
  tier?: TeamTier | string;
  in_use_tpu_units: number;
  borrowed_tpu_units: number;
}
export interface ActiveReclaim {
  workload_id: string;
  owner: string;
  requested_by?: string | null;
  deadline_at?: string | null;
  policy?: ReclaimPolicy | null;
  state: string;
}
export interface GovernanceSummary
  extends Record<"total_guaranteed_tpu_units" | "total_in_use_tpu_units" | "total_borrowed_tpu_units", number> {
  enabled: boolean;
  users: GovernanceUserSummary[];
  active_reclaims: ActiveReclaim[];
}

export type TeamRoleGrant = NullableOrgScope & { role: string };
export type TeamInviteCreated = { invite: TeamInvite; url: string; token: string };
export type TeamTokenCreated = { token: string; record: TeamToken };
export interface TeamInvite
  extends Record<"id" | "email" | "subject" | "created_by" | "created_at" | "expires_at", string> {
  roles: TeamRoleGrant[];
  accepted_at: string | null;
  revoked: boolean;
}
export interface TeamToken extends Record<"expires_at" | "last_used_at" | "revoked_at", string | null> {
  id: string;
  name: string;
  prefix: string;
  created_at: string;
}
export type TeamInviteInput = NullableOrgScope & {
  email: string;
  subject: string;
  role?: string | null;
  tier?: TeamTier;
};
export interface TeamRequest extends NullableOrgScope {
  id: string;
  kind: "capacity" | "approval";
  subject: string;
  summary: string;
  details: Record<string, unknown>;
  state: "open" | "approved" | "declined" | "withdrawn";
  created_at: string;
  resolved_at: string | null;
  resolved_by: string | null;
  resolution_note: string;
}

export interface Budget {
  id: string;
  owner: string;
  scope: "organization" | "project" | "user";
  spent: number;
  limit: number;
  forecast?: number;
  period: string;
  enforcement: "hard" | "soft";
  alertThresholds?: number[];
  acceleratorHourLimits?: Record<string, number>;
}
export interface BudgetPutInput extends CamelScope {
  limit: number;
  period: string;
  hardLimit: boolean;
  alertThresholds?: number[];
  acceleratorHourLimits?: Record<string, number>;
}

type PolicyCoreWire = Record<
  "allowed_providers" | "allowed_regions" | "allowed_capacity_classes" | "denied_accelerator_types",
  string[]
> & { max_priority: number; preemption_enabled: boolean };
type PolicyExtWire = {
  allowed_secret_references: string[];
  cross_region_transfer_policy: CrossRegionTransferPolicy;
  cross_region_allowed_buckets: string[];
  cross_region_allow_multiregion: boolean;
};
export type PolicyPutRequest = PolicyCoreWire & PolicyExtWire;
export type ApiPolicyRecord = PolicyCoreWire & Partial<PolicyExtWire> & OrgScope & { updated_at: string };

type PolicyConfig = Record<
  "allowedProviders" | "allowedRegions" | "allowedCapacityClasses" | "deniedAcceleratorTypes",
  string[]
> & { allowedSecretReferences?: string[]; maxPriority: number };
type PolicyTransferFields = {
  preemptionEnabled: boolean;
  crossRegionTransferPolicy: CrossRegionTransferPolicy;
  crossRegionAllowedBuckets: string[];
  crossRegionAllowMultiregion: boolean;
};
export type PolicyUpdatePatch = Partial<PolicyTransferFields & PolicyConfig>;
export interface SchedulingPolicy extends PolicyTransferFields {
  id: string;
  name: string;
  scope: string;
  type: "priority" | "fairness" | "preemption" | "placement";
  summary: string;
  updatedAt: string;
  configuration?: PolicyConfig;
}

export type SubjectUsage = { subject: string } & Record<
  | "workloads"
  | "settledWorkloads"
  | "leases"
  | "acceleratorHours"
  | "runningSeconds"
  | "settledCost"
  | "unpricedLeases",
  number
>;
export type ProjectUsage = CamelScope & { subjects: SubjectUsage[] };
export interface BillingReport
  extends Record<
    "accrued_cost" | "idle_cost" | "cells" | "billed_seconds" | "idle_seconds" | "unpriced_cells",
    number
  > {
  observed_at: string;
  [key: string]: unknown;
}

// ---- Fleet & Capacity ----

export type AttachmentInput = { target: string; kind: "ssh" | "tpu"; account?: string | null } & Record<
  "fleet" | "project" | "zone",
  string | null
>;
export interface AttachmentPlan {
  dry_run: true;
  fleet: string;
  fleet_path: string;
  fleet_yaml: string;
  endpoints: string[];
  actions: Array<{ step: string; argv: string[]; command?: string; summary: string; mutates: boolean; stdin: boolean }>;
  limitations: string[];
  summary: { shape: string | null; hosts: number; capacity_class: string | null; endpoint_mode: string | null };
}
export interface AttachmentJob {
  id: string;
  target: string;
  status: "running" | "succeeded" | "failed";
  progress: string[];
  result: { fleet: string; ready: boolean; cells: unknown[]; submit: string; limitations: string[] } | null;
  error: string | null;
  started_at: string;
  finished_at: string | null;
}
export interface DiscoveredTpu
  extends Record<
    "fleet" | "project" | "zone" | "name" | "node_id" | "accelerator_type" | "capacity_class" | "state",
    string
  > {
  hosts: number;
  connected: boolean;
  accounts?: string[];
  cell_state?: "ready" | "connecting" | "failing" | "waiting" | null;
  last_error?: string | null;
  next_attempt_at?: string | null;
}
export interface DiscoveryAccount {
  account: string;
  active: boolean;
  enabled: boolean;
  projects: string[];
  skipped: Record<string, string>;
  error: string | null;
}
export interface DiscoveredTpus {
  discovered_at: number | null;
  account?: string | null;
  accounts?: DiscoveryAccount[];
  projects: string[];
  tpus: DiscoveredTpu[];
  skipped: Record<string, string>;
}

export interface Cell
  extends Record<"id" | "name" | "backend" | "region" | "zone" | "topology" | "lastHeartbeat", string>,
    Partial<
      Record<"providerAccount" | "state" | "acceleratorType" | "unavailableReason" | "unavailableDetail", string>
    > {
  status: "healthy" | "starting" | "unavailable" | "draining" | "deleting" | "unknown";
  capacityClass?: CapacityClass;
  /** How many whole machines of `acceleratorType` this one cell holds. */
  workers?: number;
  observedHosts?: number;
  utilization: number;
  activeWorkloads: number;
  activeProjects?: string[];
  occupancyScope?: "fleet" | "project";
  queuedWorkloads?: number;
  availability?: { cooldownUntil?: string; consecutiveFailures: number; interruptions: number };
  resources: Array<{ name: string; used: number; total: number }>;
}
export interface CapacityLease extends Record<"id" | "owner" | "cell" | "resource" | "amount" | "expiresAt", string> {
  workloadId?: string;
  class?: CapacityClass;
  state: "active" | "activating" | "revoking" | "expired";
  spendPerHour: number;
  resourceTotals?: Record<string, number>;
}
export type AvailableShape = Record<"fleet" | "pool" | "shape" | "region", string> & {
  capacityClass: CapacityClass;
  zone?: string;
};
export interface PoolWarmth extends Record<"floor" | "warm_cells" | "warm_idle_cells" | "hourly_cost", number> {
  pool_id: string;
  window_active: boolean;
  provisioning_cells?: number;
}
export interface CapacityPoolSummary
  extends Record<"acceleratorType" | "zone" | "region", string | null>,
    Partial<Record<"provider" | "providerProject" | "providerAccount", string | null>> {
  id: string;
  fleetName: string;
  capacityClass: string;
  maxCells: number;
  minCells: number;
  enabled: boolean;
}
export type WarmthReport = { observed_at: string; pools: PoolWarmth[] };
export type LaunchLatencyReport = { observed_at: string; pools: PoolLaunchLatency[] };
export interface PoolLaunchLatency extends Record<"p95_seconds" | "median_seconds" | "slowest_seconds", number | null> {
  pool_id: string;
  accelerator_type?: string | null;
  samples: number;
  cells_in_cooldown: number;
}

export type TpuQuotaState = "known" | "usage_unknown" | "unlimited";
export type TpuQuotaStatus = "ok" | "unavailable" | "unconfigured";
export type TpuQuotaFailureCode =
  | "permission_denied"
  | "auth_required"
  | "api_disabled"
  | "project_not_found"
  | "timeout"
  | "gcloud_missing"
  | "quota_read_failed";

export interface TpuQuotaEntry
  extends Record<"zone" | "region" | "generation" | "accelerator_type" | "metric", string>,
    Record<"limit_chips" | "in_use_chips" | "free_chips" | "free_slices" | "usage_age_s", number | null> {
  capacity_class: CapacityClass;
  chips_per_slice: number;
  state: TpuQuotaState;
  usage_observed_at: string | null;
}
export interface TpuQuotaFailure
  extends Partial<Record<"summary" | "permission" | "account" | "remediation", string | null>> {
  capacity_class: CapacityClass;
  reason: string;
  code?: TpuQuotaFailureCode | string | null;
}
export interface FleetInitScriptDocument {
  fleet: string;
  script: string;
  consistent: boolean;
  supported: boolean;
  unsupported_reasons: string[];
  other_init_commands: string[];
  pools: string[];
  max_bytes: number;
}
export interface QuotaLoadOptions {
  refresh?: boolean;
  project?: string;
  account?: string;
}
export interface TpuQuotaSnapshot {
  observed_at: string;
  provider: string;
  project: string | null;
  available_projects: string[];
  status: TpuQuotaStatus;
  refreshed_at: string | null;
  age_s: number | null;
  cached: boolean;
  ttl_s: number;
  entries: TpuQuotaEntry[];
  failures: TpuQuotaFailure[];
}

// ---- Workloads & Dashboard ----

export type WorkloadStatus =
  | "queued"
  | "planning"
  | "provisioning"
  | "running"
  | "checkpointing"
  | "preempting"
  | "completed"
  | "cancelled"
  | "failed";

export interface ResourceRequest {
  cpu: number;
  memoryGb: number;
  accelerator?: string;
  acceleratorKind?: "gpu" | "tpu";
  acceleratorCount?: number;
  replicas: number;
  slices?: number;
  topology?: string;
}
export interface WorkloadSummary
  extends Partial<Record<"progress" | "budgetSpent" | "budgetLimit" | "attempt" | "checkpointGraceSeconds", number>>,
    Partial<Record<"preemptionCount" | "capacityLossCount", number>>,
    Partial<Record<"cell" | "startedAt" | "queueReason" | "phase" | "failureReason", string>>,
    Partial<Record<"reclaimDeadlineAt" | "reclaimRequestedBy" | "serviceEndpoint", string | null>> {
  id: string;
  name: string;
  org: string;
  project: string;
  user: string;
  status: WorkloadStatus;
  priority: PriorityBand;
  resources: ResourceRequest;
  submittedAt: string;
  /** Last state change the plane recorded; for a finished workload this is when it ended. */
  updatedAt?: string;
  reclaimPolicy?: ReclaimPolicy | null;
  labels?: Record<string, string>;
}
export interface TimelineEvent {
  id: string;
  timestamp: string;
  title: string;
  detail: string;
  severity: Severity;
  actor?: string;
}
export interface LogEntry {
  id: string;
  repeat?: number;
  timestamp?: string;
  level?: "DEBUG" | "INFO" | "WARN" | "ERROR";
  source?: string;
  stream?: "stdout" | "stderr" | "unknown";
  message: string;
}
export interface WorkloadSpend extends Record<"settled" | "reserved" | "leases", number> {
  workloadId: string;
  state: string;
  acceleratorHours: Record<string, number>;
  priced: boolean;
  shape?: string;
  capacityClass?: string;
  onDemandHourly?: number;
  onDemandSource: string;
}
export interface WorkloadDetail extends WorkloadSummary {
  command: string;
  checkpointUri?: string;
  leaseId?: string;
  allocation: Array<{ host: string; rack: string; resource: string; state: "ready" | "starting" | "draining" }>;
  timeline: TimelineEvent[];
  logs: LogEntry[];
  labels: Record<string, string>;
  /** Workers that have connected, which is not how far the job has got. */
  workersReady?: { ready: number; total: number };
  /** Set when the request failed, so an outage is not mistaken for a quiet workload. */
  timelineError?: string;
  logsError?: string;
  /** What a new submission can start from. Absent when the submit form cannot recreate this workload. */
  resubmit?: ResubmitSource;
}

/** `timestamp` is when the problem began; it is absent when the plane does not record that. */
export type OverviewAlert = Omit<TimelineEvent, "actor" | "timestamp"> & {
  timestamp?: string;
  link?: { section: "fleet" | "budgets" | "workloads"; workloadId?: string };
};
export interface OverviewData
  extends Record<"queued" | "running" | "fleetUtilization" | "monthlySpend" | "monthlyBudget", number> {
  /** Completed out of completed plus failed. Cancelled workloads are counted separately. */
  successRate?: number;
  outcomes?: Record<"completed" | "failed" | "cancelled", number>;
  queueTrend: Array<{ label: string; submitted: number; admitted: number }>;
  priorityQueue: Array<{ priority: PriorityBand; count: number; oldestMinutes: number }>;
  fleetBreakdown: Array<{ resource: string; used: number; total: number; pending: number }>;
  alerts: OverviewAlert[];
}
export interface SubmitWorkloadInput
  extends Partial<
      Record<
        "maxRetries" | "maxFailureRetries" | "maxPreemptionRetries" | "checkpointGraceSeconds" | "intraBandPriority",
        number
      >
    >,
    Partial<Record<"zone" | "name" | "checkpointHook" | "checkpointUri", string>> {
  fleet: string;
  shape: string;
  pods: number;
  priority: PriorityBand;
  command: string;
  estimatedDurationSeconds: number;
  checkpointable: boolean;
  environment: Record<string, string>;
  labels: Record<string, string>;
  secretMounts?: Record<string, string>;
  setup?: Record<string, unknown>;
  dependencies?: string[];
  reclaimPolicy?: ReclaimPolicy;
  namedAssets?: string[];
  tpuChips?: Record<string, unknown> | null;
  crossRegionTransferPolicy?: string | null;
  workspace?: Record<string, unknown> | null;
  canSubmitChildren?: boolean;
}
type SubmitFormFields =
  | "name"
  | "command"
  | "pods"
  | "priority"
  | "estimatedDurationSeconds"
  | "checkpointable"
  | "checkpointHook"
  | "checkpointUri"
  | "environment"
  | "labels";
export interface ResubmitSource {
  /** Every pool the workload may run in. They identify its hardware and zones. */
  poolIds: string[];
  form: Pick<SubmitWorkloadInput, SubmitFormFields>;
  /** Stored settings the submit form has no field for. */
  hidden: Omit<SubmitWorkloadInput, SubmitFormFields | "fleet" | "shape" | "zone">;
}
export interface DashboardData {
  health: ControlPlaneHealth;
  overview: OverviewData;
  workloads: WorkloadSummary[];
  cells: Cell[];
  leases: CapacityLease[];
  budgets: Budget[];
  policies: SchedulingPolicy[];
  auditEvents: AuditEvent[];
  access: { fleetInventory: boolean; fleetAudit: boolean };
}

export type CellRejection = { cell_id: string; code: string; message: string };
export interface CandidateZone
  extends Record<"free_owned_cells" | "free_shared_cells" | "cooling_cells" | "consecutive_failures", number> {
  pool_id: string;
  zone: string | null;
  preferred: boolean;
}
export interface WorkloadExplanation
  extends Record<"placement_cell_id" | "code" | "message" | "scheduling_reason", string | null> {
  workload_id: string;
  state: string;
  placeable: boolean;
  cells: CellRejection[];
  considered_cell_count: number;
  provisioning_cell_ids: string[];
  candidate_zones?: CandidateZone[];
}
export interface WorkloadProcessStatus {
  remote_id?: string | null;
  control_group?: string | null;
  pids?: number[];
  [key: string]: unknown;
}

export type DeviceMetricsQuery = {
  attempt?: number;
  window_s?: number;
  points?: number;
  offset?: number;
  end_at?: string;
};
export interface DeviceObservation {
  cell_id: string;
  host_id: string;
  device_id: string;
  platform: string;
  source: string;
  latest_at: string | null;
  stale: boolean;
  latest: {
    available: boolean | null;
    hbm_used_bytes: number | null;
    hbm_total_bytes: number | null;
    duty_cycle_percent: number | null;
    power_watts: number | null;
    temperature_celsius: number | null;
    throttled: boolean | null;
    errors: number | null;
  };
  reasons: Record<string, string>;
  series: Array<null | { samples: number; duty_cycle_percent: number | null; hbm_used_bytes: number | null }>;
}
export interface WorkloadDeviceMetrics {
  workload_id: string;
  attempt: number;
  as_of: string;
  state: "available" | "partial" | "unavailable";
  reason: string | null;
  window_s: number;
  bucket_s: number;
  latest_at: string | null;
  next_offset: number | null;
  devices: DeviceObservation[];
}

// ---- Tracking & Runs ----

export type RunStatus = "running" | "finished" | "failed" | "crashed" | "cancelled" | "killed" | "aborted" | "unknown";
export type RunVisibility = "private" | "shared" | "team";
export type EpisodeKind = "train" | "eval";
export type TrackingValue = number | "nan" | "inf" | "-inf";
export type TrackingPoint = [number, number | null, number | null, number | null];
export type CompletionSort = "recent" | "zero_variance" | "reward";
export type TableCell = TrackingValue | string | boolean | null | BlobRef;

type TrackedStep = { t: number; step: number | null };
type AttemptMeta = TrackedStep & { attempt: number; rank: number; replayed: boolean };
type EpisodeScope = { actor: string | null; env: string | null; kind: EpisodeKind; policy_version: number | null };
type AxisOpts = { x?: string; points?: number };
type ReplayOpts = PageOptions & { includeReplayed?: boolean };
type EpisodeStats = { count: number } & Record<"mean_return" | "success_rate" | "mean_length", number | null>;

/** Tracker wire types intentionally retain the store's snake_case field names. */
export interface RunSummary
  extends OrgScope,
    Record<"attempts" | "started_at" | "updated_at" | "keys_count", number>,
    Partial<Record<"owner" | "experiment_id" | "experiment", string | null>> {
  run_id: string;
  name: string;
  group: string | null;
  tags: string[];
  status: RunStatus;
  workload_id: string | null;
  workload_conflict?: boolean;
  last_step: number | null;
  summary: Record<string, unknown>;
  visibility?: RunVisibility;
  shared_with?: string[];
  pinned?: boolean;
  notes_count?: number;
  duration_s?: number | null;
  latest_metrics?: Record<string, number>;
}
export interface RunDetail
  extends RunSummary,
    Partial<Record<"hist_keys" | "episode_axes" | "envs" | "table_keys" | "media_keys", string[]>>,
    Partial<Record<"actors" | "rollouts" | "completion_groups", number>> {
  config: Record<string, unknown>;
  keys: string[];
  axes: string[];
  episodes?: { train: number; eval: number };
  attempt_list: Array<{
    attempt: number;
    started_at: number;
    first_step: number | null;
    last_step: number | null;
    status: string | null;
  }>;
  stats: {
    records: number;
    dropped: Record<"keys" | "rate" | "invalid" | "queue", number>;
    spilled: number;
  };
  errors: Array<{ segment: string; error: string }>;
}

export interface RunSeries {
  key: string;
  rank: number;
  points: TrackingPoint[];
  downsampled: boolean;
  total: number;
  nonfinite: number;
  attempts: Array<{ attempt: number; first_x: number }>;
  replayed: Array<{ attempt: number; points: Array<[number, number | null]> }>;
}
export type RunSeriesResponse = { run_id: string; x: string; series: RunSeries[] };
export type RunSeriesOptions = AxisOpts & { keys: string[]; rank?: number; includeReplayed?: boolean };
export type RunHistogramsOptions = AxisOpts & { key: string; bins?: number; rank?: number };
export type HistogramColumn = Record<"x" | "step" | "attempt" | "n" | "under" | "over" | "nonfinite", number> &
  Record<"min" | "max" | "mean" | "std", number | null> & { counts: number[] };
export interface RunHistogramsResponse {
  run_id: string;
  key: string;
  rank: number;
  x: string;
  edges: number[];
  columns: HistogramColumn[];
  total: number;
  downsampled: boolean;
}

export interface RunEpisode extends AttemptMeta, EpisodeScope {
  ret: TrackingValue;
  length: number | null;
  success: boolean | null;
  seed: number | null;
  learner_version: number | null;
  checkpoint: string | null;
  x: Record<string, number>;
  extra: Record<string, TrackingValue>;
}
export type RunRolloutsOptions = ReplayOpts & { kind?: EpisodeKind; actor?: string };
export type RunEpisodesOptions = RunRolloutsOptions & { env?: string };
export type RunEpisodesResponse = { episodes: RunEpisode[]; total: number };
export type EpisodeCurveOptions = AxisOpts & {
  metric?: "return" | "length";
  kind?: EpisodeKind;
  env?: string;
  actor?: string;
};
export type EpisodeBucket = Record<"x" | "x_min" | "x_max" | "count", number> &
  Record<"mean" | "min" | "max" | "p5" | "p25" | "p50" | "p75" | "p95" | "success_rate", number | null>;
export interface EpisodeCurveResponse {
  run_id: string;
  metric: "return" | "length";
  kind: EpisodeKind;
  x: string;
  buckets: EpisodeBucket[];
  total: number;
  nonfinite: number;
  replayed_excluded: number;
}
export interface EpisodeActor
  extends EpisodeStats,
    Record<"p50_return" | "last_return" | "mean_lag" | "max_lag", number | null> {
  actor: string | null;
  window: number;
  last_t: number;
}
export interface EpisodeEval
  extends EpisodeStats,
    Record<"policy_version" | "step" | "std_return" | "min_return" | "max_return", number | null> {
  checkpoint: string | null;
  first_t: number;
  best: boolean;
}
export type EpisodeBreakdownOptions = { kind?: EpisodeKind; last?: number };
export interface EpisodeBreakdownResponse {
  actors: EpisodeActor[];
  envs: Array<{ env: string | null; count: number; mean_return: number | null; success_rate: number | null }>;
  lag: { counts: number[] } & Record<"over" | "negative" | "count", number> &
    Record<"p50" | "p95" | "max", number | null>;
  evals: EpisodeEval[];
  replayed_excluded: number;
}

export type BlobRef = { sha256: string; content_type: string; bytes: number; available?: boolean };
export interface RunRolloutSummary extends AttemptMeta, EpisodeScope {
  id: string;
  episode_id: string;
  length: number;
  track_names: string[];
  action_names: string[] | null;
  ret: number | null;
  video: BlobRef | null;
  fps: number | null;
  x: Record<string, number>;
  seq: number;
  line: number;
}
export type RunRollout = Omit<RunRolloutSummary, "track_names"> & {
  tracks: Record<string, Array<TrackingValue | null>>;
  actions: Array<number | null> | null;
};
export type RunRolloutsResponse = { rollouts: RunRolloutSummary[]; total: number };
export type RunCompletionsOptions = ReplayOpts & { step?: number; sort?: CompletionSort };
export interface CompletionSummary
  extends AttemptMeta,
    Record<"mean_reward" | "std_reward" | "pass_rate" | "mean_tokens", number | null> {
  id: string;
  group: string;
  prompt: string;
  prompt_preview?: string;
  k: number;
  zero_variance: boolean;
  truncated: number;
}
export interface CompletionResponse {
  text: string;
  rewards: Record<string, TrackingValue>;
  reward: TrackingValue;
  advantage: TrackingValue;
  tokens: number | null;
  kl: number | null;
  truncated: boolean | null;
}
export type RunCompletion = CompletionSummary & {
  answer: string | null;
  policy_version: number | null;
  responses: CompletionResponse[];
};
export type RunCompletionsResponse = { groups: CompletionSummary[]; total: number; steps: number[] };
export type CompletionStatsOptions = { points?: number };
export interface CompletionStatsResponse {
  steps: Array<{
    step: number;
    groups: number;
    mean_reward: number | null;
    zero_variance_frac: number;
    mean_tokens: number | null;
    truncated_frac: number;
    components: Record<string, number | null>;
  }>;
}
export type RunTableOptions = { key?: string; step?: number };
export type RunTable = TrackedStep & { key: string; columns: string[]; rows: TableCell[][]; steps: number[] };
export type RunTableKeys = { keys: Array<{ key: string; count: number; last_step: number | null }> };
export type RunTableResponse = RunTable | RunTableKeys;
export type RunMediaOptions = PageOptions & { key?: string };
export type RunMediaItem = TrackedStep & { key: string; caption: string | null; blob: BlobRef };
export type RunMediaResponse = { media: RunMediaItem[]; total: number };

// ---- Collaboration & Experiments ----

export type ExperimentKind = "experiment" | "speedrun";
export type ExperimentGoal = "min" | "max";
type SharingFields = { visibility: RunVisibility; shared_with: string[] };

export interface RunCollaborationOverlay extends OrgScope, SharingFields {
  run_id: string;
  owner?: string | null;
  experiment_id: string | null;
  pinned: boolean;
  updated_at: string;
  updated_by: string;
}
export type RunSharingPatch = Partial<SharingFields> & {
  experiment_id?: string | null;
  pinned?: boolean;
  owner?: string | null;
};

export type RunCompareInput = { runIds: string[]; keys?: string[]; x?: string; points?: number };
export type RunCompareSeriesData = {
  x: number[];
  y: Array<number | null>;
  min?: Array<number | null>;
  max?: Array<number | null>;
};
export type RunCompareConfigDiffRow = { key: string; values: Record<string, unknown>; differs: boolean };
export type RunCompareMetricSummaryValue = Record<"latest" | "min" | "max" | "last_step", number | null>;
export type RunCompareMetricSummaryRow = { key: string; values: Record<string, RunCompareMetricSummaryValue> };
export interface RunCompareResponse extends OrgScope {
  x: string;
  runs: RunDetail[];
  common_keys: string[];
  all_keys: string[];
  selected_keys: string[];
  series_by_key: Record<string, Record<string, RunCompareSeriesData>>;
  config_diff: RunCompareConfigDiffRow[];
  metric_summary: RunCompareMetricSummaryRow[];
}

interface ExperimentSpec
  extends SharingFields,
    Record<"metric_key" | "group_filter" | "pinned_baseline_run_id", string | null> {
  name: string;
  subject: string;
  kind: ExperimentKind;
  description: string;
  goal: ExperimentGoal;
  target_value: number | null;
  tag_filter: string[];
}
export interface ExperimentRecord
  extends OrgScope,
    Timestamps,
    ExperimentSpec,
    Partial<Record<"notes_count" | "run_count" | "running_count", number>> {
  id: string;
  owner: string;
  leader_run_id?: string | null;
  leader_owner?: string | null;
  leader_value?: number | null;
}
export type ExperimentCreateInput = Pick<ExperimentSpec, "name"> & Partial<Omit<ExperimentSpec, "name">>;
export type ExperimentUpdatePatch = Partial<ExperimentSpec>;

export interface ExperimentLeaderboardEntry
  extends Record<
    "best_value" | "latest_value" | "delta_vs_baseline" | "steps_to_target" | "time_to_target_s" | "last_step",
    number | null
  > {
  rank: number;
  run_id: string;
  name: string;
  owner: string | null;
  status: RunStatus | string;
  visibility?: RunVisibility;
  pinned?: boolean;
  is_baseline?: boolean;
  is_record: boolean;
  reached_target: boolean;
  duration_s: number | null;
  updated_at: number;
  tags?: string[];
  group?: string | null;
}
export type ExperimentResearcherBreakdown = { owner: string; best_value: number | null } & Record<
  "run_count" | "reached_target_count" | "running_count",
  number
>;
export interface ExperimentLeaderboardResponse {
  experiment: ExperimentRecord;
  metric_key: string | null;
  goal: ExperimentGoal;
  target_value: number | null;
  baseline_run_id: string | null;
  baseline_value: number | null;
  tracker_available: boolean;
  entries: ExperimentLeaderboardEntry[];
  researcher_breakdown: ExperimentResearcherBreakdown[];
  notes_count: number;
}

type NoteCore = { target_type: "run" | "experiment"; target_id: string; body: string };
export type CollaborationNoteInput = NoteCore & { metric_ref?: string | null; step_ref?: number | null };
export interface CollaborationNote extends OrgScope, NoteCore {
  id: string;
  author: string;
  metric_ref: string | null;
  step_ref: number | null;
  created_at: string;
}
export type CollaborationResearcherSummary = { owner: string; last_active_at: number | null } & Record<
  "total_runs" | "running_runs" | "shared_runs",
  number
>;
export interface CollaborationFeedResponse extends Partial<OrgScope> {
  tracker_available: boolean;
  active_runs: RunSummary[];
  recent_runs: RunSummary[];
  experiments: ExperimentRecord[];
  recent_notes: CollaborationNote[];
  researchers: CollaborationResearcherSummary[];
}

// ---- Assistant & Research ----

export type AssistantStatus = { enabled: boolean; model: string | null; providers?: number };
export type AssistantProviderList = { providers: AssistantProvider[]; can_manage: boolean };
export type ClaudeCodeLoginStart = { started: boolean; url: string | null };
export type AssistantModelDiscovery = { models: string[]; source: "live" | "suggested"; detail: string | null };
export type OpenRouterSignInStart = { authorize_url: string; expires_at: string };
export type AssistantMessage = { role: "user" | "assistant"; content: string };
export type AssistantDraft = OrgScope & { spec: Record<string, unknown> & { name: string } };
export type ResearchSpend = {
  chip_hours: number;
  jobs_submitted: number;
  rounds: number;
  reserved_chip_hours?: number | null;
  reserved_cost_usd?: number | null;
  settled_cost_usd?: number | null;
  price_coverage_complete?: boolean;
};
export type ResearchBudget = Record<"max_jobs" | "max_chip_hours" | "max_wall_seconds", number> & {
  max_rounds: number | null;
  max_cost_usd?: number | null;
};
type ResearchAmounts = { chip_hours?: number | null; cost_usd?: number | null };
export type ResearchObjective = {
  metric: "loss" | "accuracy" | "eval_loss" | "eval_accuracy";
  direction: "min" | "max";
  target: number | null;
  plateau_rounds: number | null;
  min_delta: number;
};
export type ResearchScore = {
  job_index: number;
  value: number;
  source: "progress_report" | "training_log";
  attempt: number;
  step: number | null;
  rank: number | null;
};
export type ResearchPlanNote = { t: string | null; kind: string; text: string };
export type ResearchPlanState =
  | "proposed"
  | "approved"
  | "running"
  | "stopping"
  | "finished"
  | "stopped"
  | "failed"
  | "over_budget";

export interface AssistantProvider extends Partial<Timestamps> {
  id: string;
  name: string;
  models: string[];
  default_model: string;
  base_url?: string;
  max_steps?: number;
  enabled?: boolean;
  has_api_key?: boolean;
  preset?: string | null;
  created_by?: string;
}
export interface AssistantPreset {
  id: string;
  label: string;
  base_url: string;
  editable_url: boolean;
  key_required: boolean;
  key_url: string | null;
  sign_in: "openrouter" | "claude-code" | null;
  suggested_models: string[];
}
export type ClaudeCodeStatus = { installed: boolean; logged_in: boolean } & Record<
  "version" | "auth_method" | "subscription_type" | "detail",
  string | null
>;
export interface AssistantProviderInput {
  preset?: string;
  name?: string;
  base_url?: string;
  api_key?: string;
  models?: string[];
  default_model?: string;
  max_steps?: number;
  enabled?: boolean;
}
export type AssistantModelDiscoveryInput = Pick<AssistantProviderInput, "preset" | "base_url" | "api_key"> & {
  provider_id?: string;
};
export type OpenRouterSignInInput = Pick<AssistantProviderInput, "models" | "default_model" | "name">;
export type AssistantProviderUpdate = Partial<AssistantProviderInput> & { clear_api_key?: true };

export interface ResearchPlanSummary
  extends OrgScope,
    Record<
      "provider_id" | "model" | "stop_reason" | "approved_at" | "approved_by" | "started_at" | "finished_at",
      string | null
    >,
    Record<"created_at" | "updated_at", string | null> {
  id: string;
  title: string;
  subject: string;
  state: ResearchPlanState;
  iterate: boolean;
  payer?: "project_workload_budget";
  iteration_payer?: "configured_provider_account" | null;
  current_round: number;
  jobs_planned: number;
  budget: ResearchBudget;
  spent: ResearchSpend;
  objective?: ResearchObjective | null;
  committed?: ResearchAmounts;
  remaining?: ResearchAmounts & { jobs?: number };
  measured_overshoot?: { chip_hours?: number | null; settled_cost_usd?: number | null };
}
export interface ResearchPlanJob {
  index: number;
  name: string;
  round: number;
  spec: Record<string, unknown>;
  state: string;
  workload_id?: string;
  is_evaluation?: boolean;
  failure_reason?: string | null;
  error?: string | null;
  submitted_at?: string | null;
  loss?: { final: number | null } | null;
  score?: ResearchScore | null;
}
export interface ResearchPlan extends ResearchPlanSummary {
  goal: string;
  jobs: ResearchPlanJob[];
  workload_ids: string[];
  remaining: ResearchAmounts & { jobs: number };
  notes: ResearchPlanNote[];
}
// Owners can stop a plan even after losing READ. The receipt grants no access to its details.
export type ResearchStopReceipt = Pick<ResearchPlanSummary, "id" | "state">;
export type ResearchStopResult<T extends ResearchPlanSummary = ResearchPlan> = T | ResearchStopReceipt;

type AssistantArtifacts = { drafts: AssistantDraft[]; requests: TeamRequest[]; plans?: ResearchPlanSummary[] };
type AssistantTurnCore = AssistantArtifacts & {
  reply: string;
  steps: number;
  tool_calls: Array<{ tool: string; ok: boolean }>;
};
export type AssistantTurn = AssistantTurnCore & { provider_id?: string; model?: string };
export type AssistantChatStreamInput = Partial<OrgScope> & {
  message: string;
  conversation_id?: string;
  provider_id?: string;
  model?: string;
};
export type AssistantStreamEvent =
  | { type: "start"; conversation_id: string; provider_id?: string; model?: string; title?: string }
  | { type: "step"; step: number; max_steps: number }
  | { type: "thinking" | "text"; delta: string }
  | { type: "tool_call"; id: string; name: string; arguments: Record<string, unknown> | null }
  | { type: "tool_result"; id: string; name: string; ok: boolean; summary: string }
  | { type: "draft"; draft: AssistantDraft }
  | { type: "request"; request: TeamRequest }
  | { type: "plan"; plan: ResearchPlanSummary }
  | ({ type: "done"; message_id?: string } & AssistantTurnCore)
  | { type: "error"; detail: string };

export interface AssistantConversationSummary extends Timestamps {
  id: string;
  title: string;
  provider_id: string | null;
  model: string | null;
  message_count: number;
}
export type AssistantTraceEntry = {
  type: "tool";
  name: string;
  ok: boolean;
  summary: string;
  arguments: Record<string, unknown> | null;
};
export interface AssistantConversationMessage extends AssistantMessage, Partial<AssistantArtifacts> {
  id: string;
  created_at: string;
  trace?: AssistantTraceEntry[];
  provider_id?: string | null;
  model?: string | null;
}
export type AssistantConversation = Omit<AssistantConversationSummary, "message_count"> & {
  messages: AssistantConversationMessage[];
};

// ---- EasyDeL Workflows & Evaluations ----

export type WorkflowVisibility = "private" | "shared" | "team";
export type EasyDeLWorkflowMode =
  | "sft"
  | "preference"
  | "online_rl"
  | "agent_flow"
  | "distillation"
  | "reward"
  | "eval"
  | "serve"
  | "custom";
export type WorkflowHookTarget =
  | "pre_init"
  | "register_optimizer"
  | "reward_func"
  | "env_factory"
  | "data_transform"
  | "pre_action"
  | "post_action"
  | "custom_step";
export type HookInputValueType = "str" | "int" | "float" | "bool" | "json";
export type HookInvokeMode = "call" | "factory" | "pass_ref";
export type EasyDeLBenchmarkCategory = "math" | "science" | "coding" | "agentic" | "lm_eval";
type DiffKind = "added" | "removed" | "changed";

export interface WorkflowPackageSpec
  extends Partial<
    Record<"repo" | "ref" | "resolved_commit" | "subdirectory" | "package_spec" | "auth_secret_mount", string | null>
  > {
  id: string;
  kind: "git" | "pypi";
  label: string;
  extras: string[];
  no_deps: boolean;
  editable: boolean;
}
export type HookInputField = {
  name: string;
  value_type: HookInputValueType;
  default?: unknown;
  required: boolean;
  description: string;
};
export interface WorkflowCallableHook {
  id: string;
  label: string;
  target: WorkflowHookTarget;
  entrypoint: string;
  invoke_mode: HookInvokeMode;
  inputs: AnyMap;
  input_schema: HookInputField[];
  source_package_id?: string | null;
  enabled: boolean;
}
export interface EasyDeLRuntimeSpec
  extends Record<"repo" | "ref" | "python_executable" | "config_filename", string>,
    Record<"extra_dependencies" | "python_imports" | "extra_elarge_args", string[]> {
  install_mode: "easydel_setup" | "preinstalled" | "custom_setup";
  resolved_commit?: string | null;
  pin_ref: boolean;
  accelerator: "auto" | "tpu" | "cuda" | "cpu";
  torch_cpu: boolean;
  extra_packages: WorkflowPackageSpec[];
  python_hooks: WorkflowCallableHook[];
  custom_setup_script?: string | null;
  setup_timeout_seconds: number;
  workspace?: AnyMap | null;
}
export interface WorkflowHardwareTemplate
  extends Partial<Record<"fleet" | "shape" | "zone" | "cross_region_transfer_policy", string | null>>,
    Partial<Record<"checkpoint_hook" | "checkpoint_output_uri", string | null>>,
    Record<"pods" | "estimated_duration_seconds" | "checkpoint_grace_seconds", number>,
    Record<"max_retries" | "max_failure_retries" | "max_preemption_retries", number> {
  tpu_chips?: AnyMap | null;
  priority_band: PriorityBand;
  checkpointable: boolean;
  reclaim_policy: "requeue" | "stop";
  named_assets: string[];
}
export interface WorkflowTrackingTemplate {
  auto_link_eyvan_track: boolean;
  experiment_id?: string | null;
  run_group?: string | null;
  run_tags: string[];
  run_visibility?: WorkflowVisibility | null;
  report_progress: boolean;
}

export interface WorkflowRecord
  extends OrgScope,
    Timestamps,
    Record<"id" | "owner" | "name" | "description", string>,
    Record<"latest_version" | "launch_count" | "fork_count", number>,
    Partial<Record<"trainer_type" | "model_name" | "forked_from_id", string | null>>,
    Partial<
      Record<"last_launched_at" | "last_workload_id" | "latest_workload_state" | "latest_workload_id", string | null>
    >,
    Partial<Record<"packages_count" | "hooks_count", number>> {
  kind: "easydel_elarge";
  mode: EasyDeLWorkflowMode;
  actions: string[];
  tags: string[];
  visibility: WorkflowVisibility;
  shared_with: string[];
  forked_from_version?: number | null;
  archived: boolean;
  has_extensions?: boolean;
  can_manage?: boolean;
}
type WorkflowRevisionMeta = { version: number } & Record<
  "author" | "change_note" | "content_sha256" | "created_at",
  string
>;
export interface WorkflowRevisionRecord
  extends WorkflowRevisionMeta,
    Record<"environment" | "secret_mounts" | "labels", StrMap> {
  workflow_id: string;
  elarge_config: AnyMap;
  elarge_yaml_raw?: string | null;
  runtime: EasyDeLRuntimeSpec;
  hardware: WorkflowHardwareTemplate;
  tracking: WorkflowTrackingTemplate;
}
export type WorkflowRevisionSummary = WorkflowRevisionMeta & { packages_count: number; hooks_count: number };
export interface WorkflowLaunchRecord
  extends OrgScope,
    Record<"id" | "workflow_id" | "launched_by" | "workload_id" | "fleet" | "shape" | "created_at", string>,
    Partial<Record<"zone" | "resolved_commit" | "experiment_id", string | null>> {
  workflow_version: number;
  pods: number;
  overrides_summary: AnyMap;
}
export interface WorkflowLaunchItem
  extends Record<"workload_state" | "workload_cell_id" | "tracker_run_id" | "tracker_run_status", string | null> {
  launch: WorkflowLaunchRecord;
  workload_spend_usd: number | null;
  workload_duration_seconds: number | null;
  tracker_metrics: AnyMap | null;
}
export type WorkflowForkParentSummary = {
  id: string;
  name: string | null;
  owner: string | null;
  version: number | null;
  viewable: boolean;
};
export interface WorkflowForkChildSummary {
  id: string;
  name: string;
  owner: string;
  forked_from_version?: number | null;
  latest_version: number;
  updated_at?: string;
  launch_count?: number;
}

export interface EasyDeLModePreset extends Record<"id" | "label" | "description", string> {
  default_trainer?: string | null;
  trainers: string[];
  default_actions: Array<string | AnyMap>;
  template: AnyMap;
}
export interface EasyDeLTrainerSummary
  extends Record<"id" | "class" | "module" | "family" | "summary" | "elarge_trainer_type", string> {
  trainer?: string;
  aliases?: string[];
  launch_inputs?: Record<string, { required: boolean; why: string }>;
}
export interface EasyDeLFieldSchema
  extends Partial<
    Record<"default_expr" | "default_factory" | "help" | "doc" | "inherited_from" | "essential", string>
  > {
  name: string;
  type: string;
  required?: boolean;
  default?: unknown;
  elarge_default?: unknown;
  init_only?: boolean;
  accepts?: string[];
  choices?: unknown[];
  choices_allow_list?: boolean;
}
export interface EasyDeLSectionSchema {
  fields?: Record<string, { type?: string; default?: unknown; description?: string; choices?: unknown[] }>;
  [key: string]: unknown;
}
export type EasyDeLParserEntry = { id: string; aliases?: string[]; class?: string; module?: string; summary?: string };
export interface EasyDeLEnvironmentEntry extends EasyDeLParserEntry {
  name?: string;
  protocol?: string;
  requires_git?: boolean;
  init_params?: string[];
  [key: string]: unknown;
}
export interface EasyDeLBenchmarkSpec
  extends Record<"id" | "display_name" | "description" | "grader" | "primary_metric", string>,
    Partial<Record<"num_items" | "default_max_tokens" | "default_temperature" | "default_top_p", number | null>> {
  category: EasyDeLBenchmarkCategory | string;
  runner: "api" | "harbor" | "lm_eval" | string;
  dataset?: string | null;
  aliases: string[];
  default_k: number;
  requires_code_execution: boolean;
  requires_docker: boolean;
  default_agent?: string | null;
}
export interface EasyDeLCatalogResponse {
  etag: string;
  catalog_sha256: string;
  easydel_revision?: string | null;
  schema_revision?: string | null;
  modes: Record<string, EasyDeLModePreset>;
  trainers: EasyDeLTrainerSummary[];
  trainers_by_family: Record<string, EasyDeLTrainerSummary[]>;
  benchmarks?: EasyDeLBenchmarkSpec[];
  benchmarks_by_category?: Record<string, EasyDeLBenchmarkSpec[]>;
  elarge_schema: Record<"root_keys" | "auxiliary_roles" | "enums", AnyMap> & {
    sections: Record<string, EasyDeLSectionSchema>;
    elarge_only_trainer_keys: string[];
    elarge_environment_trainer_keys: string[];
  };
  environments: Record<"registered" | "harnesses", Array<string | EasyDeLEnvironmentEntry>>;
  tool_parsers: Array<string | EasyDeLParserEntry>;
  reasoning_parsers: Array<string | EasyDeLParserEntry>;
  actions: Record<string, { aliases?: string[]; params?: AnyMap; deprecated_params?: string[] }>;
}
export interface EasyDeLTrainerSchemaResponse
  extends EasyDeLTrainerSummary,
    Record<"mro" | "elarge_only_keys" | "elarge_environment_keys", string[]> {
  trainer: string;
  aliases: string[];
  essential: Array<{ field: string; why: string }>;
  essential_one_of: Array<{ fields: string[]; why: string }>;
  launch_inputs: Record<string, { required: boolean; why: string }>;
  elarge_defaults: AnyMap;
  constraints: Array<{ if: string; message?: string; fields: string[]; declared_in: string }>;
  total_fields: number;
  fields: EasyDeLFieldSchema[];
  yaml_launch_note?: string;
}

export type EasyDeLValidationIssue = { code: string; path: string; message: string; suggestion?: string };
export type EasyDeLSizingMemoryBreakdown = { total_gib: number } & Partial<
  Record<
    "parameters_gib" | "gradients_gib" | "optimizer_gib" | "reference_gib" | "activations_gib" | "generation_gib",
    number
  >
>;
export interface EasyDeLSelectedHardwareSizing
  extends Record<"chips" | "total_hbm_gib" | "per_chip_gib" | "utilization", number> {
  shape?: string;
  pods?: number;
  hbm_per_chip_gib?: number;
  fits: boolean;
}
export interface EasyDeLSizingEstimate
  extends Partial<Record<"parameters" | "active_parameters" | "inferred_parameters", number>>,
    Partial<Record<"total_chips" | "estimated_hbm_gib" | "available_hbm_gib", number>> {
  estimate?: EasyDeLSizingMemoryBreakdown;
  selected_hardware?: EasyDeLSelectedHardwareSizing;
  recommended?: string | null;
  fits?:
    | boolean
    | Array<
        { accelerator_type: string } & Record<"chips" | "hbm_per_chip_gib" | "per_chip_gib" | "utilization", number>
      >;
  notes?: string[];
  [key: string]: unknown;
}

export interface EasyDeLValidateRequest
  extends Partial<OrgScope>,
    Partial<Record<"environment" | "secret_mounts", StrMap>> {
  elarge_config?: AnyMap;
  elarge_yaml?: string;
  runtime?: Partial<EasyDeLRuntimeSpec>;
  hardware?: Partial<WorkflowHardwareTemplate>;
}
export interface EasyDeLValidateResponse {
  valid: boolean;
  normalized_config: AnyMap | null;
  canonical_yaml: string | null;
  errors: EasyDeLValidationIssue[];
  warnings: EasyDeLValidationIssue[];
  sizing: EasyDeLSizingEstimate | null;
}
export type EasyDeLRenderRequest = EasyDeLValidateRequest & {
  tracking?: Partial<WorkflowTrackingTemplate>;
  workflow_meta?: AnyMap;
  resolve_refs?: boolean;
};
export interface EasyDeLRenderResponse {
  yaml: string;
  launcher_python: string | null;
  command: string;
  setup?: AnyMap | null;
  setup_summary: AnyMap;
  dependencies: string[];
  tracking_env: StrMap;
  warnings: string[];
}

export interface WorkflowListOptions
  extends Partial<Record<"trainer_type" | "tag" | "owner" | "forked_from_id" | "q" | "cursor", string>> {
  scope?: "all" | "mine" | "shared" | "team";
  mode?: EasyDeLWorkflowMode;
  include_archived?: boolean;
  limit?: number;
}
export type WorkflowListResponse = { items: WorkflowRecord[]; total: number; next_cursor?: string | null };
export interface WorkflowCreateRequest extends EasyDeLValidateRequest {
  name: string;
  description?: string;
  mode?: EasyDeLWorkflowMode;
  tags?: string[];
  visibility?: WorkflowVisibility;
  shared_with?: string[];
  tracking?: Partial<WorkflowTrackingTemplate>;
  labels?: StrMap;
  change_note?: string;
}
export type WorkflowCreateResponse = { workflow: WorkflowRecord; revision: WorkflowRevisionRecord };
export type WorkflowForkResponse = WorkflowCreateResponse;
export type WorkflowPatchResponse = WorkflowCreateResponse & { created_new_revision: boolean };
export type WorkflowDeleteResponse = { workflow_id: string; archived: boolean; deleted: boolean };
export type WorkflowRevisionsResponse = { workflow_id: string; revisions: WorkflowRevisionSummary[] };
export type WorkflowRevisionResponse = { workflow_id: string; revision: WorkflowRevisionRecord };
export type WorkflowLaunchesResponse = { workflow_id: string; launches: WorkflowLaunchItem[] };
export interface WorkflowDetailResponse {
  workflow: WorkflowRecord;
  latest_revision: WorkflowRevisionRecord;
  can_manage: boolean;
  fork_parent: WorkflowForkParentSummary | null;
  forks: WorkflowForkChildSummary[];
  recent_launches: WorkflowLaunchItem[];
}
export interface WorkflowPatchRequest extends Omit<WorkflowCreateRequest, "name"> {
  expected_version?: number;
  name?: string;
  archived?: boolean;
  re_resolve_refs?: boolean;
}

export type WorkflowSemanticChange = {
  category?: string;
  path: string;
  kind?: DiffKind | string;
  before?: unknown;
  after?: unknown;
  summary?: string;
};
type NamedDiffBase = { id: string; label: string; kind: DiffKind; before: AnyMap | null; after: AnyMap | null };
export type WorkflowPackageDiffEntry = NamedDiffBase & { changed_fields: string[] };
export type WorkflowHookInputDiffEntry = { name: string; kind: DiffKind; before: unknown; after: unknown };
export type WorkflowHookDiffEntry = NamedDiffBase & {
  target?: string | null;
  input_changes: WorkflowHookInputDiffEntry[];
};
export interface WorkflowDiffResponse {
  left_label: string;
  right_label: string;
  semantic_changes: WorkflowSemanticChange[];
  yaml_unified_diff: string;
  packages_diff: WorkflowPackageDiffEntry[];
  hooks_diff: WorkflowHookDiffEntry[];
}
export interface WorkflowForkRequest
  extends Partial<OrgScope>,
    Partial<Record<"target_org_id" | "target_project_id" | "name" | "description", string>> {
  source_version?: number;
  visibility?: WorkflowVisibility;
  preserve_allowed_secret_mounts?: boolean;
}

interface LaunchHardwareOverrides
  extends Partial<OrgScope>,
    Partial<Record<"name" | "fleet" | "shape" | "zone", string>> {
  pods?: number;
  tpu_chips?: AnyMap | null;
  priority_band?: PriorityBand;
  estimated_duration_seconds?: number;
  experiment_id?: string | null;
  secret_mounts_override?: StrMap | null;
}
export interface WorkflowLaunchRequest extends LaunchHardwareOverrides {
  version?: number;
  config_overrides?: AnyMap;
  hook_inputs_overrides?: Record<string, AnyMap>;
  ref_override?: string | null;
}
export type WorkflowLaunchResponse = { launch: WorkflowLaunchRecord; workload: WorkloadDetail | AnyMap };

export type EvalLiveEndpointInput = {
  openai_url: string;
  anthropic_url?: string | null;
  served_model: string;
  api_key_secret_mount?: string | null;
};
export type EvalOptionsInput = Partial<Record<"max_tokens" | "k" | "temperature" | "top_p" | "concurrency", number>> &
  Partial<Record<"claude_max_output_tokens" | "max_retries" | "num_fewshot" | "limit", number>> &
  Partial<Record<"reasoning_effort" | "agent" | "output_dir", string>>;
export interface EvalKickoffRequest extends LaunchHardwareOverrides {
  inference_workflow_id?: string;
  inference_version?: number;
  live_endpoint?: EvalLiveEndpointInput;
  benchmarks: string[];
  eval_options?: EvalOptionsInput;
  runtime?: Partial<EasyDeLRuntimeSpec>;
  run_group?: string | null;
  run_tags?: string[];
  save_as_workflow?: boolean;
  visibility?: WorkflowVisibility;
}
export interface EvaluationPreflight extends OrgScope {
  review_id: string;
  submitted: false;
  target: "workflow" | "live_endpoint";
  inference_workflow_id: string | null;
  inference_version: number | null;
  benchmarks: string[];
  hardware: { fleet: string; shape: string; pods: number; zone: string | null };
  eligibility: { approval_required: boolean; placeable_now: boolean | null; requires_preemption?: boolean };
  locality: {
    named_asset_count: number;
    preferred_cell_count: number;
    cross_region_transfer_policy: "allow" | "warn" | "ban";
  };
  estimated_duration_seconds: number;
  max_retries: number;
  estimated_cost: number | null;
  estimated_cost_with_retries: number | null;
  budget_blocked: boolean | null;
}
export type EvalKickoffResponse = {
  workload: WorkloadDetail | AnyMap;
  workflow: WorkflowRecord | null;
  launch: WorkflowLaunchRecord | null;
  eval_config: AnyMap;
  benchmarks: string[];
};
export type EvaluationBenchmarkMetrics = Record<string, number | string | null>;
export interface EvaluationRunSummary
  extends Record<"workload_id" | "name" | "state" | "submitted_by" | "created_at", string>,
    Record<"fleet" | "shape" | "inference_workflow_id" | "inference_workflow_name", string | null>,
    Record<"workflow_id" | "tracker_run_id" | "tracker_run_status", string | null> {
  /** Null when the caller cannot see the workflow that names it. */
  model?: string | null;
  pods: number;
  spend_usd: number | null;
  duration_seconds: number | null;
  benchmarks: string[];
  live_metrics: Record<string, EvaluationBenchmarkMetrics>;
  raw_metrics: AnyMap;
}
export type EvaluationListResponse = { items: EvaluationRunSummary[]; total: number };
export interface EvaluationRunDetail extends EvaluationRunSummary {
  launch_id: string | null;
  inference_version: number | null;
  tracker: "available" | "unconfigured" | "unavailable";
  missing_benchmarks: string[];
}

// ---- Managed Inference ----

export type InferenceEngineKind = "esurge" | "vllm" | "sglang" | "custom";
export type InferenceDeploymentState = "active" | "paused" | "scaled_to_zero" | "deleting" | "deleted";
export type InferenceReplicaState =
  | "provisioning"
  | "warming"
  | "ready"
  | "preemption_warn"
  | "draining"
  | "replacing"
  | "terminated";
export type InterruptionKind = "spot_preemption" | "scheduled_maintenance" | "host_unhealthy" | "operator_drain";
export type InterruptionSource = "worker_metadata" | "provider_poll" | "operator";
export type InferenceDecisionKind =
  | "scale_out"
  | "scale_in"
  | "scale_to_zero"
  | "wake_from_zero"
  | "proactive_replace"
  | "drain_start"
  | "retire_replica"
  | "health_replace";

export interface HostInterruptionNotice {
  kind: InterruptionKind;
  source: InterruptionSource;
  detected_at: string;
  deadline_at?: string | null;
  notice_window_s?: number | null;
  detail: string;
}

export interface InferenceEngineSpec
  extends Partial<Record<"served_model_name" | "reasoning_parser" | "tool_parser", string | null>>,
    Partial<Record<"compilation_cache_uri" | "workflow_id" | "command_override", string | null>>,
    Partial<Record<"metrics_port" | "max_model_len" | "max_num_seqs" | "max_num_batched_tokens", number | null>>,
    Partial<Record<"hbm_utilization" | "tensor_parallel_size" | "workflow_version", number | null>>,
    Record<"environment" | "secret_mounts", Record<string, string>>,
    Record<"model" | "metrics_path" | "health_path" | "dtype", string>,
    Record<"model_aliases" | "extra_args" | "dependencies", string[]> {
  engine: InferenceEngineKind;
  port: number;
  enable_prefix_caching: boolean;
  elarge_config?: Record<string, unknown> | null;
  easydel_runtime?: EasyDeLRuntimeSpec | null;
}

export interface InferenceCapacityPolicy {
  fleet?: string | null;
  shape: string;
  pods: number;
  zones: string[];
  capacity_class: string;
  spot_strict: boolean;
  multi_zone_race_width: number;
}

export type InferenceDrainPolicy = Record<
  "soft_overlap_fraction" | "max_soft_overlap_s" | "min_overlap_notice_s" | "drain_timeout_s",
  number
> &
  Record<"safety_margin_s" | "max_surge_replicas" | "hot_standby_replicas" | "unhealthy_failure_threshold", number>;

export type InferenceAutoscalePolicy = { enabled: boolean } & Record<
  "min_replicas" | "target_replicas" | "max_replicas" | "target_inflight_per_replica",
  number
> &
  Record<"scale_up_queue_threshold" | "scale_up_kv_utilization" | "scale_down_kv_utilization", number> &
  Record<"scale_up_cooldown_s" | "scale_down_cooldown_s" | "idle_scale_to_zero_s", number> &
  Record<"max_scale_up_step" | "max_scale_down_step" | "telemetry_staleness_s" | "cold_start_hold_timeout_s", number>;

export type InferenceRouterPolicy = Record<"prefix_chunk_chars" | "prefix_ttl_s" | "prefix_max_entries", number> &
  Record<"weight_prefix_hit" | "weight_load" | "weight_kv_pressure" | "weight_ttft", number> &
  Record<"kv_soft_limit" | "preemption_warn_penalty" | "max_connect_retries" | "request_timeout_s", number>;

export interface InferenceReplicaTelemetry
  extends Record<"running_requests" | "waiting_requests" | "active_tokens" | "consecutive_health_failures", number>,
    Partial<Record<"kv_cache_utilization" | "tokens_per_second" | "engine_cache_hit_rate", number | null>>,
    Partial<Record<"ttft_ms_ewma" | "tpot_ms_ewma" | "max_generation_slots", number | null>> {
  observed_at?: string | null;
}

export interface InferenceDeploymentRecord
  extends OrgScope,
    Timestamps,
    Record<"id" | "slug" | "name" | "description" | "owner", string>,
    Record<"coordinator_workload_id" | "api_key_prefix" | "api_key_rotated_at", string> {
  state: InferenceDeploymentState;
  reviewed_hourly_limit?: number | null;
  desired_replicas: number;
  revision: number;
  engine_spec: InferenceEngineSpec;
  capacity_policy: InferenceCapacityPolicy;
  drain_policy: InferenceDrainPolicy;
  autoscale_policy: InferenceAutoscalePolicy;
  router_policy: InferenceRouterPolicy;
  last_request_at?: string | null;
}

export interface InferenceReplicaRecord
  extends Timestamps,
    Partial<Record<"cell_id" | "zone" | "endpoint_url" | "metrics_url", string | null>>,
    Partial<Record<"replacing_replica_id" | "replaced_by_replica_id", string | null>>,
    Partial<Record<"soft_overlap_until" | "drain_started_at" | "drain_deadline_at" | "ready_at", string | null>> {
  deployment_id: string;
  replica_id: string;
  deployment_revision: number;
  workload_generation: number;
  state: InferenceReplicaState;
  is_surge: boolean;
  interruption_notice?: HostInterruptionNotice | null;
  telemetry: InferenceReplicaTelemetry;
}

export interface InferenceDecisionRecord {
  deployment_id: string;
  sequence: number;
  kind: InferenceDecisionKind;
  from_replicas: number;
  to_replicas: number;
  replica_id?: string | null;
  replacement_replica_id?: string | null;
  reason: string;
  metrics_snapshot: Record<string, unknown>;
  decided_at: string;
}

type InferenceAggregateMetrics = Record<
  "ready_replicas" | "total_running_requests" | "total_waiting_requests" | "total_tokens_per_second",
  number
> &
  Partial<Record<"mean_kv_utilization" | "mean_prefix_hit_rate" | "mean_ttft_ms" | "mean_tpot_ms", number | null>>;

export type InferenceFleetAggregate = InferenceAggregateMetrics &
  Record<"warming_replicas" | "provisioning_replicas" | "preemption_warn_replicas" | "draining_replicas", number>;
export type InferenceTelemetryPoint = InferenceAggregateMetrics & { observed_at: string; desired_replicas: number };

type DeploymentPaths = {
  deployment: InferenceDeploymentRecord;
  unified_endpoint_path: string;
  deployment_endpoint_path: string;
};
export type InferenceDeploymentListItem = DeploymentPaths & { summary: InferenceFleetAggregate; can_manage: boolean };
export type InferenceDeploymentCreateResponse = DeploymentPaths & { api_key?: string | null; replayed: boolean };
export type InferenceDeploymentDetailResponse = InferenceDeploymentListItem & {
  replicas: InferenceReplicaRecord[];
  decisions: InferenceDecisionRecord[];
  telemetry_history?: InferenceTelemetryPoint[];
};

type EngineSpecPatch = Partial<InferenceEngineSpec> & { engine: InferenceEngineKind; model?: string };
type CapacityPolicyPatch = Partial<InferenceCapacityPolicy> & { shape: string };
export interface InferenceApprovalSpec {
  slug: string;
  name: string;
  max_hourly_cost: number;
  evaluation?: { workload_id: string; generation: number };
  engine_spec: { workflow_id: string; workflow_version: number };
  capacity_policy: { fleet: string; shape: string; pods: number };
  autoscale_policy: Pick<InferenceAutoscalePolicy, "min_replicas" | "target_replicas" | "max_replicas">;
}
export type InferenceLifecycleChange = { deployment_id: string; revision: number; updated_at: string } & (
  | { action: "scale"; desired_replicas: number; replica_id?: never }
  | { action: "drain"; replica_id: string; desired_replicas?: never }
  | { action: "pause" | "resume" | "retire"; desired_replicas?: never; replica_id?: never }
);
export type InferenceApprovalRequest = InferenceApprovalSpec & { expected_subject: string };
export type InferenceLifecycleRequest = InferenceLifecycleChange & { expected_subject: string };
export interface InferenceLifecycleReceipt {
  approval_id: string;
  expires_at: string;
}
export interface InferenceApprovalReceipt extends InferenceLifecycleReceipt {
  max_pods: number;
}

export interface InferenceDeploymentUpdateRequest {
  name?: string;
  description?: string;
  engine_spec?: EngineSpecPatch;
  capacity_policy?: CapacityPolicyPatch;
  drain_policy?: Partial<InferenceDrainPolicy>;
  autoscale_policy?: Partial<InferenceAutoscalePolicy>;
  router_policy?: Partial<InferenceRouterPolicy>;
}
export interface InferenceDeploymentCreateRequest extends InferenceDeploymentUpdateRequest, Partial<OrgScope> {
  slug: string;
  name: string;
  engine_spec: EngineSpecPatch;
  capacity_policy: CapacityPolicyPatch;
  api_key?: string;
  idempotency_key?: string;
}
export type InferenceDeploymentScaleRequest = {
  desired_replicas: number;
  min_replicas?: number;
  max_replicas?: number;
};
export type InferenceApiKeyResponse = Record<"deployment_id" | "api_key" | "api_key_prefix" | "rotated_at", string>;
