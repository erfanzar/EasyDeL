// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { RunDetail, RunStatus, RunSummary, RunVisibility } from "./tracking";

export type ExperimentKind = "experiment" | "speedrun";

export type ExperimentGoal = "min" | "max";

export interface RunCollaborationOverlay {
  org_id: string;
  project_id: string;
  run_id: string;
  owner?: string | null;
  visibility: RunVisibility;
  shared_with: string[];
  experiment_id: string | null;
  pinned: boolean;
  updated_at: string;
  updated_by: string;
}

export interface RunSharingPatch {
  visibility?: RunVisibility;
  shared_with?: string[];
  experiment_id?: string | null;
  pinned?: boolean;
  owner?: string | null;
}

export interface RunCompareInput {
  runIds: string[];
  keys?: string[];
  x?: string;
  points?: number;
}

export interface RunCompareSeriesData {
  x: number[];
  y: Array<number | null>;
  min?: Array<number | null>;
  max?: Array<number | null>;
}

export interface RunCompareConfigDiffRow {
  key: string;
  values: Record<string, unknown>;
  differs: boolean;
}

export interface RunCompareMetricSummaryValue {
  latest: number | null;
  min: number | null;
  max: number | null;
  last_step: number | null;
}

export interface RunCompareMetricSummaryRow {
  key: string;
  values: Record<string, RunCompareMetricSummaryValue>;
}

export interface RunCompareResponse {
  org_id: string;
  project_id: string;
  x: string;
  runs: RunDetail[];
  common_keys: string[];
  all_keys: string[];
  selected_keys: string[];
  series_by_key: Record<string, Record<string, RunCompareSeriesData>>;
  config_diff: RunCompareConfigDiffRow[];
  metric_summary: RunCompareMetricSummaryRow[];
}

export interface ExperimentRecord {
  id: string;
  org_id: string;
  project_id: string;
  name: string;
  subject: string;
  kind: ExperimentKind;
  description: string;
  metric_key: string | null;
  goal: ExperimentGoal;
  target_value: number | null;
  group_filter: string | null;
  tag_filter: string[];
  visibility: RunVisibility;
  shared_with: string[];
  owner: string;
  pinned_baseline_run_id: string | null;
  created_at: string;
  updated_at: string;
  notes_count?: number;
  run_count?: number;
  running_count?: number;
  leader_run_id?: string | null;
  leader_owner?: string | null;
  leader_value?: number | null;
}

export interface ExperimentCreateInput {
  name: string;
  subject?: string;
  kind?: ExperimentKind;
  description?: string;
  metric_key?: string | null;
  goal?: ExperimentGoal;
  target_value?: number | null;
  group_filter?: string | null;
  tag_filter?: string[];
  visibility?: RunVisibility;
  shared_with?: string[];
  pinned_baseline_run_id?: string | null;
}

export type ExperimentUpdatePatch = Partial<ExperimentCreateInput>;

export interface ExperimentLeaderboardEntry {
  rank: number;
  run_id: string;
  name: string;
  owner: string | null;
  status: RunStatus | string;
  visibility?: RunVisibility;
  pinned?: boolean;
  is_baseline?: boolean;
  is_record: boolean;
  best_value: number | null;
  latest_value: number | null;
  delta_vs_baseline: number | null;
  reached_target: boolean;
  steps_to_target: number | null;
  time_to_target_s: number | null;
  last_step: number | null;
  duration_s: number | null;
  updated_at: number;
  tags?: string[];
  group?: string | null;
}

export interface ExperimentResearcherBreakdown {
  owner: string;
  run_count: number;
  best_value: number | null;
  reached_target_count: number;
  running_count: number;
}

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

export interface CollaborationNote {
  id: string;
  org_id: string;
  project_id: string;
  target_type: "run" | "experiment";
  target_id: string;
  author: string;
  body: string;
  metric_ref: string | null;
  step_ref: number | null;
  created_at: string;
}

export interface CollaborationNoteInput {
  target_type: "run" | "experiment";
  target_id: string;
  body: string;
  metric_ref?: string | null;
  step_ref?: number | null;
}

export interface CollaborationResearcherSummary {
  owner: string;
  total_runs: number;
  running_runs: number;
  shared_runs: number;
  last_active_at: number | null;
}

export interface CollaborationFeedResponse {
  org_id?: string;
  project_id?: string;
  tracker_available: boolean;
  active_runs: RunSummary[];
  recent_runs: RunSummary[];
  experiments: ExperimentRecord[];
  recent_notes: CollaborationNote[];
  researchers: CollaborationResearcherSummary[];
}
