// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { describe, expect, it } from "vitest";

import {
  applyEma,
  buildUPlotAxes,
  computeIntegerStepSplits,
  computeXRange,
  computeYRange,
  formatAxisX,
  INTEGER_STEP_INCRS,
} from "./uplotShared";

describe("uplotShared", () => {
  it("applies EMA with explicit gap-reset semantics", () => {
    const input: Array<number | null> = [2, 4, null, 8];

    expect(applyEma(input, 0.5, { resetOnGap: true })).toEqual([2, 3, null, 8]);
    expect(applyEma(input, 0.5, { resetOnGap: false })).toEqual([2, 3, null, 5.5]);
    expect(applyEma([2, Number.NaN, 8], 0, { resetOnGap: true })).toEqual([2, null, 8]);
  });

  it("builds step, time, and custom axes from theme tokens", () => {
    const token = (name: string) => `var(${name})`;
    const [stepX, yAxis] = buildUPlotAxes("step", token);
    const [timeX] = buildUPlotAxes("time", token);
    const [customX] = buildUPlotAxes("env_steps", token);

    expect(stepX.incrs).toBe(INTEGER_STEP_INCRS);
    expect(typeof stepX.splits).toBe("function");
    expect(timeX.incrs).toBeUndefined();
    expect(typeof customX.values).toBe("function");
    expect(yAxis.size).toBe(56);
    expect(computeIntegerStepSplits(1, 2, 6)).toEqual([1, 2]);
    expect(formatAxisX(2, "step")).toBe("2");
    expect(computeXRange(1, 1, "step")).toEqual([0, 2]);
    expect(computeYRange(0, 0)).toEqual([-0.5, 0.5]);
  });
});
