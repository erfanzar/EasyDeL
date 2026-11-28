// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

export type PriorityBand = "production" | "interactive" | "batch";

export type Severity = "info" | "success" | "warning" | "critical";

export type SessionPermission =
  | "read"
  | "submit"
  | "operate"
  | "manage_project"
  | "manage_own_capacity"
  | "manage_fleet";

export interface EffectiveProjectScope {
  orgId: string;
  projectId: string;
  displayName: string;
  registered: boolean;
  enabled: boolean;
  /** Server truth: false for disabled or registry-invalid scopes, true for legacy scopes. */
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

export interface ControlPlaneHealth {
  status: string;
  service: string;
}

export interface StorageGcpContext {
  on_gcp: boolean;
  project: string | null;
  zone: string | null;
  region: string | null;
  accelerator_type: string | null;
  source: string;
}

export interface StorageRegionalBucket {
  bucket: string;
  uri: string;
  location: string;
}

export interface StorageMonitoringBucket {
  bucket: string;
  uri: string;
  location: string;
  prefix: string;
}

export interface StorageStatus {
  configured: boolean;
  auto_create: boolean;
  config_path: string;
  project: string | null;
  monitoring: StorageMonitoringBucket | null;
  regional: Record<string, StorageRegionalBucket>;
  context: StorageGcpContext;
}

export interface StorageRegionCheckInput {
  uri: string;
  region?: string;
  strict?: boolean;
  allowed_buckets?: string[];
}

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

export interface WebhookSubscription {
  id: string;
  org_id: string;
  project_id: string;
  url: string;
  secret?: string;
  entity_types: string[];
  actions: string[];
  enabled?: boolean;
  created_at?: string;
  updated_at?: string;
}

export interface WebhookCreateInput {
  url: string;
  secret: string;
  entity_types?: string[];
  actions?: string[];
}

export interface ManagedArtifact {
  uri: string;
  kind: string;
  org_id: string;
  project_id: string;
  state: string;
  record_generation: number;
  size_bytes: number;
  sha256: string | null;
  object_version: string | null;
  created_at: string;
  updated_at: string;
  quarantine_reason?: string | null;
}

export interface ProjectRecord {
  org_id: string;
  id: string;
  display_name: string;
  owner: string;
  labels?: Record<string, string>;
  enabled: boolean;
  created_at?: string;
  updated_at?: string;
  created_by?: string;
}

export interface ProjectRegisterInput {
  orgId: string;
  projectId: string;
  displayName: string;
  owner: string;
  enabled?: boolean;
  labels?: Record<string, string>;
}

export interface DurableRoleGrant {
  subject: string;
  grant: {
    role: string;
    org_id: string | null;
    project_id: string | null;
  };
  expires_at?: string | null;
  reason?: string;
  granted_by?: string;
  granted_at?: string;
}

export interface RoleGrantIssueInput {
  subject: string;
  role: string;
  orgId?: string | null;
  projectId?: string | null;
  reason?: string;
}

export interface RoleGrantRevokeInput {
  subject: string;
  role: string;
  orgId?: string;
  projectId?: string;
}
