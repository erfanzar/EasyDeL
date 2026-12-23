// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { describe, expect, it } from "vitest";

import { accessibleRoute, parseRoute, routeHash } from "./routing";

describe("dashboard routing", () => {
  it("keeps project-scoped routes when fleet panels are unavailable", () => {
    const availability = { fleet: false, audit: false };

    expect(accessibleRoute({ section: "workloads" }, availability)).toEqual({ section: "workloads" });
    expect(accessibleRoute({ section: "workloads", workloadId: "wl/1" }, availability)).toEqual({
      section: "workloads",
      workloadId: "wl/1",
    });
    expect(accessibleRoute({ section: "budgets" }, availability)).toEqual({ section: "budgets" });
  });

  it("falls back from a forbidden fleet deep link without treating navigation as authority", () => {
    expect(accessibleRoute(parseRoute("#/fleet"), { fleet: false })).toEqual({ section: "overview" });
    expect(accessibleRoute(parseRoute("#/audit"), { audit: false })).toEqual({ section: "overview" });
    expect(routeHash({ section: "fleet" })).toBe("#/fleet");
  });

  it("preserves a fleet route when the independently loaded endpoint is available", () => {
    expect(accessibleRoute({ section: "fleet" }, { fleet: true })).toEqual({ section: "fleet" });
  });
});

describe("hash queries", () => {
  it("ignores a notice query after the route", () => {
    expect(parseRoute("#/settings?assistant=openrouter-connected")).toEqual({ section: "settings" });
    expect(parseRoute("#/settings?assistant_error=denied")).toEqual({ section: "settings" });
  });
});

describe("settings and team routes", () => {
  it("links to one settings section and one team tab", () => {
    const storage = { section: "settings", settingsSection: "storage" } as const;
    expect(routeHash(storage)).toBe("#/settings/storage");
    expect(parseRoute(routeHash(storage))).toEqual(storage);
    const invites = { section: "team", teamTab: "invites" } as const;
    expect(routeHash(invites)).toBe("#/team/invites");
    expect(parseRoute(routeHash(invites))).toEqual(invites);
    expect(parseRoute("#/settings/unknown")).toEqual({ section: "settings" });
    expect(parseRoute("#/team/unknown")).toEqual({ section: "team" });
  });

  it("opens Team from old #/users links, or Settings for people who cannot manage the team", () => {
    expect(parseRoute("#/users")).toEqual({ section: "team" });
    expect(accessibleRoute(parseRoute("#/users"), { team: false })).toEqual({ section: "settings" });
    expect(accessibleRoute(parseRoute("#/users"), { team: false, settings: false })).toEqual({ section: "overview" });
  });
});

describe("every section the rail offers", () => {
  it("parses back to itself, so pressing it and reloading land in the same place", () => {
    for (const section of [
      "workloads",
      "workflows",
      "inference",
      "evaluations",
      "runs",
      "experiments",
      "fleet",
      "capacity",
      "billing",
      "budgets",
      "audit",
    ] as const) {
      expect(parseRoute(routeHash({ section }))).toEqual({ section });
    }
  });
});

describe("EasyDeL workflow routes", () => {
  it("round trips workflow list, detail, tabs, and diff queries cleanly", () => {
    expect(parseRoute("#/workflows")).toEqual({ section: "workflows" });
    const detail = { section: "workflows", workflowId: "wf_123" } as const;
    expect(routeHash(detail)).toBe("#/workflows/wf_123");
    expect(parseRoute(routeHash(detail))).toEqual(detail);

    const diffVersions = {
      section: "workflows",
      workflowId: "wf_123",
      tab: "diff",
      diffQuery: { from: 1, to: 3 },
    } as const;
    expect(routeHash(diffVersions)).toBe("#/workflows/wf_123/diff?from=1&to=3");
    expect(parseRoute(routeHash(diffVersions))).toEqual(diffVersions);

    const diffParent = {
      section: "workflows",
      workflowId: "wf_123",
      tab: "diff",
      diffQuery: { against: "fork_parent" },
    } as const;
    expect(routeHash(diffParent)).toBe("#/workflows/wf_123/diff?against=fork_parent");
    expect(parseRoute(routeHash(diffParent))).toEqual(diffParent);

    expect(accessibleRoute(diffParent, { workflows: false })).toEqual({ section: "overview" });
    expect(accessibleRoute(diffParent, { workflows: true })).toEqual(diffParent);
  });

  it("round trips standalone inference and evaluations kickoff deep links", () => {
    expect(parseRoute("#/inference")).toEqual({ section: "inference" });
    expect(routeHash({ section: "inference" })).toBe("#/inference");

    expect(parseRoute("#/evaluations")).toEqual({ section: "evaluations" });
    const results = { section: "evaluations", evaluationId: "wl_trial-1" } as const;
    expect(routeHash(results)).toBe("#/evaluations?workload=wl_trial-1");
    expect(parseRoute(routeHash(results))).toEqual(results);
    expect(parseRoute("#/evaluations?workload=../private")).toEqual({ section: "evaluations" });
    expect(parseRoute("#/evaluations?workload=wl_trial-1&endpoint=private")).toEqual(results);
    expect(accessibleRoute(results, { evaluations: false })).toEqual({ section: "overview" });
    const withInference = { section: "evaluations", inferenceWorkflowId: "wf_serve_01" } as const;
    expect(routeHash(withInference)).toBe("#/evaluations?inference=wf_serve_01");
    expect(parseRoute(routeHash(withInference))).toEqual(withInference);

    const withEndpoint = {
      section: "evaluations",
      endpointUrl: "http://10.0.0.12:11556/v1",
      servedModel: "Qwen/Qwen3-32B",
    } as const;
    expect(routeHash(withEndpoint)).toBe("#/evaluations");
    expect(parseRoute("#/evaluations?endpoint=private&model=internal")).toEqual({ section: "evaluations" });
    expect(parseRoute("#/evaluations?inference=wf_serve_01&endpoint=private")).toEqual(withInference);

    expect(accessibleRoute(withInference, { evaluations: false })).toEqual({ section: "overview" });
    expect(accessibleRoute(withInference, { evaluations: true })).toEqual(withInference);
    expect(accessibleRoute({ section: "inference" }, { inference: false })).toEqual({ section: "overview" });
  });
});

describe("multi-run compare and experiment routes", () => {
  it("parses #/runs/compare?ids=... before generic runId and round trips cleanly", () => {
    const route = { section: "runs", compareIds: ["run-a", "run/b"] } as const;
    expect(routeHash(route)).toBe("#/runs/compare?ids=run-a,run%2Fb");
    expect(parseRoute(routeHash(route))).toEqual(route);
    expect(parseRoute("#/runs/compare")).toEqual({ section: "runs", compareIds: [] });
  });

  it("round trips experiment detail routes and enforces section availability", () => {
    const route = { section: "experiments", experimentId: "exp_123" } as const;
    expect(routeHash(route)).toBe("#/experiments/exp_123");
    expect(parseRoute(routeHash(route))).toEqual(route);
    expect(accessibleRoute(route, { experiments: false })).toEqual({ section: "overview" });
    expect(accessibleRoute(route, { experiments: true })).toEqual(route);
  });
});

describe("run tracking routes", () => {
  it("round trips the list and encoded run identifiers", () => {
    expect(parseRoute("#/runs")).toEqual({ section: "runs" });
    const route = { section: "runs", runId: "ppo/seed 3" } as const;
    expect(routeHash(route)).toBe("#/runs/ppo%2Fseed%203");
    expect(parseRoute(routeHash(route))).toEqual(route);
    expect(parseRoute("#/runs/%E0%A4%A")).toEqual({ section: "runs" });
  });

  it("round trips episode and histogram tabs while preserving the default charts route", () => {
    for (const tab of ["config", "episodes", "histograms"] as const) {
      const route = { section: "runs", runId: "ppo/seed 3", tab } as const;
      expect(routeHash(route)).toBe(`#/runs/ppo%2Fseed%203/${tab}`);
      expect(parseRoute(routeHash(route))).toEqual(route);
    }
    expect(parseRoute("#/runs/run-1/unknown")).toEqual({ section: "runs", runId: "run-1" });
    expect(parseRoute("#/runs/run-1/charts")).toEqual({ section: "runs", runId: "run-1" });
    expect(parseRoute("#/workloads/wl-1/episodes")).toEqual({ section: "workloads", workloadId: "wl-1" });
  });

  it("honours read availability on run deep links", () => {
    expect(accessibleRoute(parseRoute("#/runs/run-1"), { runs: false })).toEqual({ section: "overview" });
  });
});

describe("the quota section", () => {
  it("is a first-class route so a zone choice can be linked to", () => {
    expect(parseRoute("#/capacity")).toEqual({ section: "capacity" });
    expect(routeHash({ section: "capacity" })).toBe("#/capacity");
  });

  it("falls back when the identity cannot read the pools the quota is resolved from", () => {
    // The route resolves its provider project from capacity pool records, so a
    // reader without fleet authority must not mount it and issue a 403.
    expect(accessibleRoute(parseRoute("#/capacity"), { capacity: false })).toEqual({ section: "overview" });
    expect(accessibleRoute(parseRoute("#/capacity"), { capacity: true })).toEqual({ section: "capacity" });
  });
});
