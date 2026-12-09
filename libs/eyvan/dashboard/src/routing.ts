// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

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
  | "settings";

export type RunTab = "charts" | "episodes" | "histograms" | "rollouts" | "completions" | "media";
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
  | { section: "evaluations"; inferenceWorkflowId?: string; endpointUrl?: string; servedModel?: string }
  | { section: "runs"; compareIds: string[] }
  | { section: "runs"; runId: string; tab?: RunTab }
  | { section: "experiments"; experimentId: string }
  | { section: "research"; planId: string };

export type SectionAvailability = Partial<Record<Section, boolean>>;

/** Keep a forbidden deep link from mounting panels that issue fleet-only reads. */
export function accessibleRoute(route: Route, availability: SectionAvailability): Route {
  return availability[route.section] === false ? { section: "overview" } : route;
}

export function parseRoute(hash = globalThis.location?.hash ?? ""): Route {
  // A query after the route (`#/settings?assistant=...`) is a notice for the
  // page, never part of the route itself, except `#/runs/compare?ids=...`.
  const raw = hash.replace(/^#\/?/, "");
  const queryIdx = raw.indexOf("?");
  const path = queryIdx === -1 ? raw : raw.slice(0, queryIdx);
  const query = queryIdx === -1 ? "" : raw.slice(queryIdx + 1);
  const [section, id, tab] = path.split("/");
  if (section === "runs" && id === "compare") {
    const params = new URLSearchParams(query);
    const idsParam = params.get("ids") ?? "";
    const compareIds = [
      ...new Set(
        idsParam
          .split(",")
          .map((item) => {
            const trimmed = item.trim();
            if (!trimmed) return "";
            try {
              return decodeURIComponent(trimmed);
            } catch {
              return trimmed;
            }
          })
          .filter(Boolean),
      ),
    ];
    return { section: "runs", compareIds };
  }
  if (section === "workflows" && id) {
    try {
      const workflowId = decodeURIComponent(id);
      const validTab = tab === "launches" || tab === "lineage" || tab === "diff" || tab === "config" ? tab : undefined;
      if (validTab === "diff" && query) {
        const params = new URLSearchParams(query);
        const fromRaw = params.get("from");
        const toRaw = params.get("to");
        const againstRaw = params.get("against");
        const diffQuery: WorkflowDiffQuery = {};
        if (againstRaw === "fork_parent") {
          diffQuery.against = "fork_parent";
        } else {
          const fromNum = fromRaw ? Number.parseInt(fromRaw, 10) : NaN;
          const toNum = toRaw ? Number.parseInt(toRaw, 10) : NaN;
          if (Number.isFinite(fromNum) && fromNum >= 1) diffQuery.from = fromNum;
          if (Number.isFinite(toNum) && toNum >= 1) diffQuery.to = toNum;
        }
        return {
          section: "workflows",
          workflowId,
          tab: "diff",
          ...(Object.keys(diffQuery).length > 0 ? { diffQuery } : {}),
        };
      }
      return {
        section: "workflows",
        workflowId,
        ...(validTab ? { tab: validTab } : {}),
      };
    } catch (error) {
      if (!(error instanceof URIError)) throw error;
      return { section: "workflows" };
    }
  }
  if (section === "experiments" && id) {
    try {
      return { section: "experiments", experimentId: decodeURIComponent(id) };
    } catch (error) {
      if (!(error instanceof URIError)) throw error;
      return { section: "experiments" };
    }
  }
  if (section === "research" && id) {
    try {
      return { section: "research", planId: decodeURIComponent(id) };
    } catch (error) {
      if (!(error instanceof URIError)) throw error;
      return { section: "research" };
    }
  }
  if (section === "inference" && id) {
    try {
      return { section: "inference", deploymentId: decodeURIComponent(id) };
    } catch (error) {
      if (!(error instanceof URIError)) throw error;
      return { section: "inference" };
    }
  }
  if ((section === "workloads" || section === "runs") && id) {
    try {
      return section === "runs"
        ? {
            section: "runs",
            runId: decodeURIComponent(id),
            ...(tab === "episodes" ||
            tab === "histograms" ||
            tab === "rollouts" ||
            tab === "completions" ||
            tab === "media"
              ? { tab }
              : {}),
          }
        : { section: "workloads", workloadId: decodeURIComponent(id) };
    } catch (error) {
      if (!(error instanceof URIError)) throw error;
      // Browser hashes may come from malformed external links, not routeHash.
      // Keep the list usable without requesting an invalid workload detail.
      return { section };
    }
  }
  if (section === "evaluations") {
    if (query) {
      const params = new URLSearchParams(query);
      const inferenceWorkflowId = params.get("inference")?.trim() || undefined;
      const endpointUrl = params.get("endpoint")?.trim() || undefined;
      const servedModel = params.get("model")?.trim() || undefined;
      if (inferenceWorkflowId || endpointUrl || servedModel) {
        return {
          section: "evaluations",
          ...(inferenceWorkflowId ? { inferenceWorkflowId } : {}),
          ...(endpointUrl ? { endpointUrl } : {}),
          ...(servedModel ? { servedModel } : {}),
        };
      }
    }
    return { section: "evaluations" };
  }
  // Every section the rail offers, or the rail has an item that navigates to
  // the overview. `billing` was missing here while it had a nav entry, a page,
  // and an availability flag -- so pressing Billing set the hash, the hash
  // parsed back to overview, and the section could only be reached by not
  // reloading.
  if (
    [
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
      "settings",
    ].includes(section)
  ) {
    return { section: section as Section };
  }
  // Team accounts first shipped as their own `#/users` section; keep those links working.
  if (section === "users") return { section: "settings" };
  return { section: "overview" };
}

export function routeHash(route: Route): string {
  if ("compareIds" in route) {
    const ids = route.compareIds.map((id) => encodeURIComponent(id)).join(",");
    return ids ? `#/runs/compare?ids=${ids}` : "#/runs/compare";
  }
  if ("runId" in route) {
    const suffix = route.tab && route.tab !== "charts" ? `/${route.tab}` : "";
    return `#/runs/${encodeURIComponent(route.runId)}${suffix}`;
  }
  if ("experimentId" in route) {
    return `#/experiments/${encodeURIComponent(route.experimentId)}`;
  }
  if ("workflowId" in route) {
    const suffix = route.tab && route.tab !== "graph" ? `/${route.tab}` : "";
    let query = "";
    if (route.tab === "diff" && route.diffQuery) {
      const params = new URLSearchParams();
      if (route.diffQuery.against === "fork_parent") {
        params.set("against", "fork_parent");
      } else {
        if (route.diffQuery.from !== undefined) params.set("from", String(route.diffQuery.from));
        if (route.diffQuery.to !== undefined) params.set("to", String(route.diffQuery.to));
      }
      const qs = params.toString();
      if (qs) query = `?${qs}`;
    }
    return `#/workflows/${encodeURIComponent(route.workflowId)}${suffix}${query}`;
  }
  if (
    route.section === "evaluations" &&
    ("inferenceWorkflowId" in route || "endpointUrl" in route || "servedModel" in route)
  ) {
    const params = new URLSearchParams();
    if ("inferenceWorkflowId" in route && route.inferenceWorkflowId) params.set("inference", route.inferenceWorkflowId);
    if ("endpointUrl" in route && route.endpointUrl) params.set("endpoint", route.endpointUrl);
    if ("servedModel" in route && route.servedModel) params.set("model", route.servedModel);
    const qs = params.toString();
    return qs ? `#/evaluations?${qs}` : "#/evaluations";
  }
  if ("workloadId" in route) {
    return `#/workloads/${encodeURIComponent(route.workloadId)}`;
  }
  if ("planId" in route) {
    return `#/research/${encodeURIComponent(route.planId)}`;
  }
  if ("deploymentId" in route) {
    return `#/inference/${encodeURIComponent(route.deploymentId)}`;
  }
  return `#/${route.section}`;
}

export function navigate(route: Route): void {
  globalThis.location.hash = routeHash(route);
}
