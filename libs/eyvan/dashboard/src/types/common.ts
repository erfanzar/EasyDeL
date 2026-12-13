// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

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
