// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { lazy, Suspense, type ReactNode } from "react";

import type { LineChartProps } from "../LineChart";

// Do not load a canvas library on auth, fleet, or other non-chart routes.
const LineChart = lazy(() => import("../LineChart").then((module) => ({ default: module.LineChart })));

export interface LazyLineChartProps extends LineChartProps {
  fallback?: ReactNode;
}

export function LazyLineChart({
  fallback = <div className="chart-empty">Loading chart…</div>,
  ...props
}: LazyLineChartProps) {
  return (
    <Suspense fallback={fallback}>
      <LineChart {...props} />
    </Suspense>
  );
}
