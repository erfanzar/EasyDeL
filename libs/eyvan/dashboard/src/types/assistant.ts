// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { OrgScope, Timestamps } from "./common";
import type { TeamRequest } from "./governance";

export type AssistantStatus = { enabled: boolean; model: string | null; providers?: number };
export type AssistantProviderList = { providers: AssistantProvider[]; can_manage: boolean };
export type ClaudeCodeLoginStart = { started: boolean; url: string | null };
export type AssistantModelDiscovery = { models: string[]; source: "live" | "suggested"; detail: string | null };
export type OpenRouterSignInStart = { authorize_url: string; expires_at: string };
export type AssistantMessage = { role: "user" | "assistant"; content: string };
export type AssistantDraft = OrgScope & { spec: Record<string, unknown> & { name: string } };
export type ResearchSpend = { chip_hours: number; jobs_submitted: number; rounds: number };
export type ResearchBudget = Record<"max_jobs" | "max_chip_hours" | "max_wall_seconds", number> & {
  max_rounds: number | null;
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
  current_round: number;
  jobs_planned: number;
  budget: ResearchBudget;
  spent: ResearchSpend;
}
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
export interface ResearchPlan extends ResearchPlanSummary {
  goal: string;
  jobs: ResearchPlanJob[];
  workload_ids: string[];
  remaining: { jobs: number; chip_hours: number };
  notes: ResearchPlanNote[];
}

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
