// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { CamelScope, NullableOrgScope, OrgScope } from "./common";

export type TeamTier = "admin" | "trusted" | "user";
export type ReclaimPolicy = "requeue" | "stop";
export type CrossRegionTransferPolicy = "allow" | "warn" | "ban";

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
