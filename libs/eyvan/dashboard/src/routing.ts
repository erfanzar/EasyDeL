// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { SettingsSection } from "./pages/SettingsPage";
import type { TeamTab } from "./pages/TeamPage";

export type Section =
  | "overview"
  | "workloads"
  | "workflows"
  | "inference"
  | "evaluations"
  | "runs"
  | "experiments"
  | "research"
  | "fleet"
  | "capacity"
  | "billing"
  | "budgets"
  | "audit"
  | "assistant"
  | "team"
  | "settings";

export type RunTab = "charts" | "config" | "episodes" | "histograms" | "rollouts" | "completions" | "media";
export type WorkflowTab = "graph" | "launches" | "lineage" | "diff" | "config";

export interface WorkflowDiffQuery {
  from?: number;
  to?: number;
  against?: "fork_parent";
}

export type Route =
  | { section: Section }
  | { section: "workloads"; workloadId: string }
  | { section: "workflows"; workflowId: string; tab?: WorkflowTab; diffQuery?: WorkflowDiffQuery }
  | { section: "inference"; deploymentId: string }
  | { section: "evaluations"; evaluationId: string }
  | { section: "evaluations"; inferenceWorkflowId?: string }
  | { section: "runs"; compareIds: string[] }
  | { section: "runs"; runId: string; tab?: RunTab }
  | { section: "experiments"; experimentId: string }
  | { section: "research"; planId: string }
  | { section: "team"; teamTab: TeamTab }
  | { section: "settings"; settingsSection: SettingsSection };

export type SectionAvailability = Partial<Record<Section, boolean>>;

const SECTIONS = new Set<string>([
  "workloads",
  "workflows",
  "inference",
  "evaluations",
  "runs",
  "experiments",
  "research",
  "fleet",
  "capacity",
  "billing",
  "budgets",
  "audit",
  "assistant",
  "team",
  "settings",
]);
const RUN_TABS = new Set<string>(["config", "episodes", "histograms", "rollouts", "completions", "media"]);
const WORKFLOW_TABS = new Set<string>(["launches", "lineage", "diff", "config"]);
const TEAM_TABS = new Set<string>(["users", "invites", "grants", "reservations"] satisfies TeamTab[]);
const SETTINGS_SECTIONS = new Set<string>([
  "personal",
  "assistant",
  "storage",
  "webhooks",
  "access",
] satisfies SettingsSection[]);

function tryDecode(value: string): string | null {
  try {
    return decodeURIComponent(value);
  } catch (error) {
    if (error instanceof URIError) return null;
    throw error;
  }
}

export const accessibleRoute = (route: Route, availability: SectionAvailability): Route => {
  if (availability[route.section] !== false) return route;
  // Old #/users links also led people without admin rights to their own tokens, which are in Settings.
  return { section: route.section === "team" && availability.settings !== false ? "settings" : "overview" };
};

export const isEvidenceId = (id: unknown): id is string =>
  typeof id === "string" && /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(id);

export function parseRoute(hash = globalThis.location?.hash ?? ""): Route {
  const raw = hash.replace(/^#\/?/, "");
  const queryIdx = raw.indexOf("?");
  const path = queryIdx === -1 ? raw : raw.slice(0, queryIdx);
  const query = queryIdx === -1 ? "" : raw.slice(queryIdx + 1);
  const [section, id, tab] = path.split("/");

  if (section === "runs" && id === "compare") {
    const compareIds = [
      ...new Set(
        (new URLSearchParams(query).get("ids") ?? "")
          .split(",")
          .map((item) => {
            const trimmed = item.trim();
            return trimmed ? (tryDecode(trimmed) ?? trimmed) : "";
          })
          .filter(Boolean),
      ),
    ];
    return { section: "runs", compareIds };
  }

  if (
    id &&
    (section === "workflows" ||
      section === "experiments" ||
      section === "research" ||
      section === "inference" ||
      section === "workloads" ||
      section === "runs")
  ) {
    const decoded = tryDecode(id);
    if (decoded === null) return { section };
    if (section === "experiments") return { section, experimentId: decoded };
    if (section === "research") return { section, planId: decoded };
    if (section === "inference") return { section, deploymentId: decoded };
    if (section === "workloads") return { section, workloadId: decoded };
    if (section === "runs") {
      return { section, runId: decoded, ...(tab && RUN_TABS.has(tab) ? { tab: tab as RunTab } : {}) };
    }
    const validTab = tab && WORKFLOW_TABS.has(tab) ? (tab as WorkflowTab) : undefined;
    if (validTab === "diff" && query) {
      const params = new URLSearchParams(query);
      const diffQuery: WorkflowDiffQuery = {};
      if (params.get("against") === "fork_parent") {
        diffQuery.against = "fork_parent";
      } else {
        const fromNum = Number.parseInt(params.get("from") ?? "", 10);
        const toNum = Number.parseInt(params.get("to") ?? "", 10);
        if (Number.isFinite(fromNum) && fromNum >= 1) diffQuery.from = fromNum;
        if (Number.isFinite(toNum) && toNum >= 1) diffQuery.to = toNum;
      }
      return { section, workflowId: decoded, tab: "diff", ...(Object.keys(diffQuery).length ? { diffQuery } : {}) };
    }
    return { section, workflowId: decoded, ...(validTab ? { tab: validTab } : {}) };
  }

  if (section === "evaluations" && query) {
    const params = new URLSearchParams(query);
    const evaluationId = params.get("workload");
    if (evaluationId !== null) {
      return isEvidenceId(evaluationId) ? { section, evaluationId } : { section };
    }
    const inferenceWorkflowId = params.get("inference")?.trim() || undefined;
    if (inferenceWorkflowId) return { section, inferenceWorkflowId };
  }
  if (section === "team" && TEAM_TABS.has(id)) return { section, teamTab: id as TeamTab };
  if (section === "settings" && SETTINGS_SECTIONS.has(id)) return { section, settingsSection: id as SettingsSection };
  if (SECTIONS.has(section)) return { section: section as Section };
  return { section: section === "users" ? "team" : "overview" };
}

export function routeHash(route: Route): string {
  if ("evaluationId" in route) return `#/evaluations?workload=${encodeURIComponent(route.evaluationId)}`;
  if ("compareIds" in route) {
    const ids = route.compareIds.map(encodeURIComponent).join(",");
    return ids ? `#/runs/compare?ids=${ids}` : "#/runs/compare";
  }
  if ("runId" in route) {
    return `#/runs/${encodeURIComponent(route.runId)}${route.tab && route.tab !== "charts" ? `/${route.tab}` : ""}`;
  }
  if ("experimentId" in route) return `#/experiments/${encodeURIComponent(route.experimentId)}`;
  if ("workflowId" in route) {
    const suffix = route.tab && route.tab !== "graph" ? `/${route.tab}` : "";
    const params = new URLSearchParams();
    if (route.tab === "diff" && route.diffQuery) {
      if (route.diffQuery.against === "fork_parent") params.set("against", "fork_parent");
      else {
        if (route.diffQuery.from !== undefined) params.set("from", String(route.diffQuery.from));
        if (route.diffQuery.to !== undefined) params.set("to", String(route.diffQuery.to));
      }
    }
    const qs = params.toString();
    return `#/workflows/${encodeURIComponent(route.workflowId)}${suffix}${qs ? `?${qs}` : ""}`;
  }
  if ("inferenceWorkflowId" in route && route.inferenceWorkflowId) {
    return `#/evaluations?${new URLSearchParams({ inference: route.inferenceWorkflowId })}`;
  }
  if ("workloadId" in route) return `#/workloads/${encodeURIComponent(route.workloadId)}`;
  if ("planId" in route) return `#/research/${encodeURIComponent(route.planId)}`;
  if ("deploymentId" in route) return `#/inference/${encodeURIComponent(route.deploymentId)}`;
  if ("teamTab" in route) return `#/team/${route.teamTab}`;
  if ("settingsSection" in route) return `#/settings/${route.settingsSection}`;
  return `#/${route.section}`;
}

export function navigate(route: Route): void {
  globalThis.location.hash = routeHash(route);
}
