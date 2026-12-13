// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { OrgScope, PageOptions } from "./common";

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
