// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { TeamRequest } from "./governance";

export interface AssistantStatus {
  enabled: boolean;
  model: string | null;
  providers?: number;
}

/** Provider keys are write-only; admin-only fields are omitted for other users. */
export interface AssistantProvider {
  id: string;
  name: string;
  models: string[];
  default_model: string;
  base_url?: string;
  max_steps?: number;
  enabled?: boolean;
  has_api_key?: boolean;
  /** The preset the provider was created from; null for hand-configured providers. */
  preset?: string | null;
  created_by?: string;
  created_at?: string;
  updated_at?: string;
}

export interface AssistantProviderList {
  providers: AssistantProvider[];
  can_manage: boolean;
}

/** A provider the plane knows how to talk to; admins pick one and paste a key. */
export interface AssistantPreset {
  id: string;
  label: string;
  /** Empty for `custom`, whose URL the admin types. */
  base_url: string;
  editable_url: boolean;
  key_required: boolean;
  /** Where an admin gets a key, when the provider has a page for it. */
  key_url: string | null;
  /** `claude-code` signs the plane host's Claude Code CLI in; no key is stored. */
  sign_in: "openrouter" | "claude-code" | null;
  suggested_models: string[];
}

/** What the plane host's Claude Code CLI reports about itself. */
export interface ClaudeCodeStatus {
  installed: boolean;
  version: string | null;
  logged_in: boolean;
  auth_method: string | null;
  subscription_type: string | null;
  detail: string | null;
}

/** The sign-in runs in a browser on the plane host; `url` is set when it can be opened from here. */
export interface ClaudeCodeLoginStart {
  started: boolean;
  url: string | null;
}

/** With a preset the server fills name, base URL and models it can infer. */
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

export interface AssistantModelDiscoveryInput {
  preset?: string;
  base_url?: string;
  api_key?: string;
  /** Use this stored provider's key, so an edit never needs the key again. */
  provider_id?: string;
}

export interface AssistantModelDiscovery {
  models: string[];
  /** `suggested` when the live listing failed; `detail` then says why. */
  source: "live" | "suggested";
  detail: string | null;
}

export interface OpenRouterSignInInput {
  models?: string[];
  default_model?: string;
  name?: string;
}

export interface OpenRouterSignInStart {
  authorize_url: string;
  expires_at: string;
}

export type AssistantProviderUpdate = Partial<AssistantProviderInput> & { clear_api_key?: true };

export interface AssistantMessage {
  role: "user" | "assistant";
  content: string;
}

/** A submission the assistant prepared; nothing runs until the user confirms it. */
export interface AssistantDraft {
  org_id: string;
  project_id: string;
  spec: Record<string, unknown> & { name: string };
}

export type ResearchPlanState =
  | "proposed"
  | "approved"
  | "running"
  | "stopping"
  | "finished"
  | "stopped"
  | "failed"
  | "over_budget";

/** What a research plan may spend; the plane enforces it, never the model. */
export interface ResearchBudget {
  max_jobs: number;
  max_chip_hours: number;
  max_wall_seconds: number;
  max_rounds: number | null;
}

export interface ResearchSpend {
  chip_hours: number;
  jobs_submitted: number;
  rounds: number;
}

/**
 * The list view of a research plan (`plan_summary`). A plan is never a
 * workload draft: it is approved as a whole and the plane submits its jobs.
 */
export interface ResearchPlanSummary {
  id: string;
  title: string;
  subject: string;
  org_id: string;
  project_id: string;
  state: ResearchPlanState;
  iterate: boolean;
  provider_id: string | null;
  model: string | null;
  current_round: number;
  jobs_planned: number;
  budget: ResearchBudget;
  spent: ResearchSpend;
  stop_reason: string | null;
  approved_at: string | null;
  approved_by: string | null;
  started_at: string | null;
  finished_at: string | null;
  created_at: string | null;
  updated_at: string | null;
}

/** One job of a plan with its workload's current (raw) state, `not_submitted`, `refused` or `unknown`. */
export interface ResearchPlanJob {
  index: number;
  name: string;
  round: number;
  spec: Record<string, unknown>;
  state: string;
  workload_id?: string;
  failure_reason?: string | null;
  error?: string | null;
  submitted_at?: string | null;
}

export interface ResearchPlanNote {
  t: string | null;
  kind: string;
  text: string;
}

/** One plan in full (`plan_document`). */
export interface ResearchPlan extends ResearchPlanSummary {
  goal: string;
  jobs: ResearchPlanJob[];
  workload_ids: string[];
  remaining: { jobs: number; chip_hours: number };
  notes: ResearchPlanNote[];
}

export interface AssistantTurn {
  reply: string;
  steps: number;
  tool_calls: Array<{ tool: string; ok: boolean }>;
  drafts: AssistantDraft[];
  requests: TeamRequest[];
  /** Research plans proposed this turn; each waits for its owner's approval. */
  plans?: ResearchPlanSummary[];
  provider_id?: string;
  model?: string;
}

/** One streamed chat turn; the plane fills org/project from the client's scope when omitted. */
export interface AssistantChatStreamInput {
  message: string;
  conversation_id?: string;
  org_id?: string;
  project_id?: string;
  provider_id?: string;
  model?: string;
}

/** One NDJSON line of `POST /api/v1/assistant/chat/stream`. */
export type AssistantStreamEvent =
  | { type: "start"; conversation_id: string; provider_id?: string; model?: string; title?: string }
  | { type: "step"; step: number; max_steps: number }
  | { type: "thinking"; delta: string }
  | { type: "text"; delta: string }
  | { type: "tool_call"; id: string; name: string; arguments: Record<string, unknown> | null }
  | { type: "tool_result"; id: string; name: string; ok: boolean; summary: string }
  | { type: "draft"; draft: AssistantDraft }
  | { type: "request"; request: TeamRequest }
  | { type: "plan"; plan: ResearchPlanSummary }
  | {
      type: "done";
      reply: string;
      steps: number;
      tool_calls: Array<{ tool: string; ok: boolean }>;
      drafts: AssistantDraft[];
      requests: TeamRequest[];
      plans?: ResearchPlanSummary[];
      message_id?: string;
    }
  | { type: "error"; detail: string };

export interface AssistantConversationSummary {
  id: string;
  title: string;
  provider_id: string | null;
  model: string | null;
  created_at: string;
  updated_at: string;
  message_count: number;
}

/** A tool call saved with an assistant message. */
export interface AssistantTraceEntry {
  type: "tool";
  name: string;
  ok: boolean;
  summary: string;
  arguments: Record<string, unknown> | null;
}

export interface AssistantConversationMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
  trace?: AssistantTraceEntry[];
  drafts?: AssistantDraft[];
  requests?: TeamRequest[];
  /** Omitted when the turn proposed no plan. */
  plans?: ResearchPlanSummary[];
  provider_id?: string | null;
  model?: string | null;
}

export interface AssistantConversation {
  id: string;
  title: string;
  provider_id: string | null;
  model: string | null;
  created_at: string;
  updated_at: string;
  messages: AssistantConversationMessage[];
}
