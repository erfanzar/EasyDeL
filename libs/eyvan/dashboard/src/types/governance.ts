// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

export interface TeamUser {
  subject: string;
  email: string;
  display_name: string;
  disabled: boolean;
  created_at: string;
  created_by: string;
  /** Governance rules; a null field means "no rule". Older planes omit the whole object. */
  rules?: TeamUserRules;
  /** Derived by the plane: admin, trusted or user. Older planes omit it. */
  tier?: TeamTier;
  trusted?: boolean;
  /** Optional explicit override for idle-capacity borrowing; null falls back to tier default. */
  can_borrow?: boolean | null;
}

export type TeamTier = "admin" | "trusted" | "user";

export type ReclaimPolicy = "requeue" | "stop";

export interface TeamUserRules {
  allowed_fleets: string[] | null;
  approval_tpu_threshold: number | null;
  guaranteed_tpu_units: number | null;
  /** Hard cap on TPU units in use or queued; null means no limit. */
  max_tpu_units: number | null;
  max_cpu_units: number | null;
  max_gpu_units: number | null;
  /** Optional override for borrowing idle TPU capacity; null uses the account's tier default. */
  can_borrow?: boolean | null;
}

export interface GovernanceUserSummary {
  subject: string;
  tier?: TeamTier | string;
  guaranteed_tpu_units: number | null;
  max_tpu_units: number | null;
  can_borrow?: boolean | null;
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

export interface GovernanceSummary {
  enabled: boolean;
  total_guaranteed_tpu_units: number;
  total_in_use_tpu_units: number;
  total_borrowed_tpu_units: number;
  users: GovernanceUserSummary[];
  active_reclaims: ActiveReclaim[];
}

export interface TeamRoleGrant {
  role: string;
  org_id: string | null;
  project_id: string | null;
}

export interface TeamInvite {
  id: string;
  email: string;
  subject: string;
  roles: TeamRoleGrant[];
  created_by: string;
  created_at: string;
  expires_at: string;
  accepted_at: string | null;
  revoked: boolean;
}

export interface TeamToken {
  id: string;
  name: string;
  prefix: string;
  created_at: string;
  expires_at: string | null;
  last_used_at: string | null;
  revoked_at: string | null;
}

export interface TeamInviteInput {
  email: string;
  subject: string;
  /** Send either a tier or a custom role, never both. */
  role?: string | null;
  tier?: TeamTier;
  org_id: string | null;
  project_id: string | null;
}

export interface TeamInviteCreated {
  invite: TeamInvite;
  url: string;
  token: string;
}

export interface TeamTokenCreated {
  token: string;
  record: TeamToken;
}

export interface TeamRequest {
  id: string;
  kind: "capacity" | "approval";
  subject: string;
  org_id: string | null;
  project_id: string | null;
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

export interface BudgetPutInput {
  orgId: string;
  projectId: string;
  limit: number;
  period: string;
  hardLimit: boolean;
  alertThresholds?: number[];
  acceleratorHourLimits?: Record<string, number>;
}

export type CrossRegionTransferPolicy = "allow" | "warn" | "ban";

export interface ApiPolicyRecord {
  org_id: string;
  project_id: string;
  allowed_providers: string[];
  allowed_regions: string[];
  allowed_capacity_classes: string[];
  denied_accelerator_types: string[];
  allowed_secret_references?: string[];
  max_priority: number;
  preemption_enabled: boolean;
  cross_region_transfer_policy?: CrossRegionTransferPolicy;
  cross_region_allowed_buckets?: string[];
  cross_region_allow_multiregion?: boolean;
  updated_at: string;
}

export interface PolicyPutRequest {
  allowed_providers: string[];
  allowed_regions: string[];
  allowed_capacity_classes: string[];
  denied_accelerator_types: string[];
  allowed_secret_references: string[];
  max_priority: number;
  preemption_enabled: boolean;
  cross_region_transfer_policy: CrossRegionTransferPolicy;
  cross_region_allowed_buckets: string[];
  cross_region_allow_multiregion: boolean;
}

export interface PolicyUpdatePatch {
  preemptionEnabled?: boolean;
  crossRegionTransferPolicy?: CrossRegionTransferPolicy;
  crossRegionAllowedBuckets?: string[];
  crossRegionAllowMultiregion?: boolean;
  allowedProviders?: string[];
  allowedRegions?: string[];
  allowedCapacityClasses?: string[];
  deniedAcceleratorTypes?: string[];
  allowedSecretReferences?: string[];
  maxPriority?: number;
}

export interface SchedulingPolicy {
  id: string;
  name: string;
  scope: string;
  type: "priority" | "fairness" | "preemption" | "placement";
  summary: string;
  /**
   * Whether this project's workloads may be preempted for higher-priority work.
   *
   * Named for what it controls. It was `enabled`, which read as "is this policy
   * in force" -- so a toggle labelled that way silently turned preemption off
   * for the project rather than disabling the policy.
   */
  preemptionEnabled: boolean;
  /** Policy governing cross-region GCS transfers from TPU workloads. */
  crossRegionTransferPolicy: CrossRegionTransferPolicy;
  /** GCS buckets explicitly exempt from cross-region transfer enforcement. */
  crossRegionAllowedBuckets: string[];
  /** Whether multi-region buckets containing the TPU region are permitted. */
  crossRegionAllowMultiregion: boolean;
  updatedAt: string;
  configuration?: {
    allowedProviders: string[];
    allowedRegions: string[];
    allowedCapacityClasses: string[];
    deniedAcceleratorTypes: string[];
    allowedSecretReferences?: string[];
    maxPriority: number;
  };
}

/** One person's settled usage in a project. */
export interface SubjectUsage {
  subject: string;
  workloads: number;
  settledWorkloads: number;
  leases: number;
  acceleratorHours: number;
  runningSeconds: number;
  settledCost: number;
  /** Leases on pools declaring no unit price. Their cost reads zero and is not. */
  unpricedLeases: number;
}

export interface ProjectUsage {
  orgId: string;
  projectId: string;
  subjects: SubjectUsage[];
}

export interface BillingReport {
  observed_at: string;
  accrued_cost: number;
  idle_cost: number;
  /** Named rather than left to the index signature: the billing page reads
   *  them, and `unpriced_cells` is what separates "free" from "not costed". */
  cells: number;
  billed_seconds: number;
  idle_seconds: number;
  unpriced_cells: number;
  [key: string]: unknown;
}
