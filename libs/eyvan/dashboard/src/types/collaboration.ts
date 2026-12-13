// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { OrgScope, Timestamps } from "./common";
import type { RunDetail, RunStatus, RunSummary, RunVisibility } from "./tracking";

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
