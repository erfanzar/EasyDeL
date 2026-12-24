// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { Budget } from "../types";
import { BudgetsPage } from "./BudgetsPage";

afterEach(cleanup);

const budget = (spent: number): Budget => ({
  id: "acme/research",
  owner: "research",
  scope: "project",
  spent,
  limit: 100,
  period: "monthly",
  enforcement: "hard",
});

describe("a project with no budget or policy", () => {
  it("states the rules in effect and lets only an admin create them", () => {
    const page = (admin: boolean) => (
      <BudgetsPage
        budgets={[]}
        policies={[]}
        onPolicyToggle={async (p) => p}
        onPolicyUpdate={async (p) => p}
        onSaveBudget={async () => budget(0)}
        canManageProject={admin}
      />
    );
    const { rerender } = render(page(true));
    expect(
      screen.getByText("Defaults in effect: preemption on, cross-region transfer allowed, any region."),
    ).toBeDefined();
    expect(screen.getByText(/No project spending limit applies/)).toBeDefined();
    expect(screen.getByRole("button", { name: "Create budget" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Create policy" })).toBeDefined();

    rerender(page(false));
    expect(screen.queryByRole("button", { name: /^Create/ })).toBeNull();
    expect(screen.getByText(/Ask a project admin to create a budget/)).toBeDefined();
  });
});

describe("budget bar and state", () => {
  it.each([
    [78, "On track", "progress-accent"],
    [85, "Near limit", "progress-amber"],
    [95, "Near limit", "progress-amber"],
    [100, "Over limit", "progress-red"],
  ])("colours the bar at %i%% to match %s", (spent, state, tone) => {
    render(
      <BudgetsPage budgets={[budget(spent)]} policies={[]} onPolicyToggle={async (p) => p} canManageProject={false} />,
    );
    expect(screen.getByText(state)).toBeDefined();
    const bar = screen.getByRole("progressbar", { name: "research current budget usage" });
    expect(bar.firstElementChild?.classList.contains(tone)).toBe(true);
  });
});
