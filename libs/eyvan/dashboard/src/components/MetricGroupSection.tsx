// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  formatChartValue,
  GROUP_PAGE_INCREMENT,
  INITIAL_GROUP_PAGE_SIZE,
  splitMetricKey,
  type MetricGroup,
} from "../lib/metricGrouping";
import type { RunSeries } from "../types";
import { LazyLineChart } from "./charts/LazyLineChart";
import * as U from "./ui";

export interface MetricGroupSectionProps {
  group: MetricGroup;
  expanded: boolean;
  onToggle: () => void;
  activeSubgroup: string;
  onSelectSubgroup: (subgroupId: string) => void;
  visibleLimit: number;
  onShowMore: (nextLimit: number) => void;
  seriesByKey: ReadonlyMap<string, RunSeries>;
  fetchedKeys: ReadonlySet<string>;
  loadingKeys: ReadonlySet<string>;
  x: string;
  smoothing: number;
  density: 2 | 3;
}

function latestFiniteValue(series: RunSeries | undefined): number | null {
  if (!series?.points.length) return null;
  let bestX = -Infinity,
    bestVal: number | null = null;
  for (const [ptX, val] of series.points) {
    if (val !== null && Number.isFinite(val) && ptX >= bestX) {
      bestX = ptX;
      bestVal = val;
    }
  }
  return bestVal;
}

/** Put groups that only ever hold one chart into one shared grid, at the position of the first of them. */
export function mergeSingleChartGroups(groups: readonly MetricGroup[], all: readonly MetricGroup[]): MetricGroup[] {
  const singleIds = new Set(all.filter((g) => g.keys.length === 1 && !g.noisy).map((g) => g.id));
  if (singleIds.size < 2) return [...groups];
  const singles = groups.filter((g) => singleIds.has(g.id));
  if (!singles.length) return [...groups];
  const merged: MetricGroup = {
    ...singles[0],
    id: "single-charts",
    label: all.some((g) => g.id === "metrics" && !singleIds.has(g.id)) ? "Other metrics" : "Metrics",
    defaultExpanded: true,
    keys: singles.flatMap((g) => g.keys),
    subgroups: [],
  };
  return groups.flatMap((g) => (g === singles[0] ? [merged] : singleIds.has(g.id) ? [] : [g]));
}

export function resolveVisibleGroupKeys(
  group: MetricGroup,
  activeSubgroup: string,
  visibleLimit: number,
): { filteredKeys: string[]; visibleKeys: string[]; resolvedSubgroup: string } {
  const subgroup = activeSubgroup !== "all" ? group.subgroups.find((i) => i.id === activeSubgroup) : undefined;
  const filteredKeys = subgroup ? subgroup.keys : group.keys;
  return {
    filteredKeys,
    visibleKeys: filteredKeys.slice(0, Math.max(1, visibleLimit)),
    resolvedSubgroup: subgroup ? subgroup.id : "all",
  };
}

export function MetricGroupSection({
  group,
  expanded,
  onToggle,
  activeSubgroup,
  onSelectSubgroup,
  visibleLimit,
  onShowMore,
  seriesByKey,
  fetchedKeys,
  loadingKeys,
  x,
  smoothing,
  density,
}: MetricGroupSectionProps) {
  const { filteredKeys, visibleKeys, resolvedSubgroup } = resolveVisibleGroupKeys(group, activeSubgroup, visibleLimit);
  const remaining = Math.max(0, filteredKeys.length - visibleKeys.length);
  const allUnfetchedAndLoading =
    expanded &&
    visibleKeys.length > 0 &&
    !visibleKeys.some((k) => seriesByKey.has(k)) &&
    visibleKeys.some((k) => loadingKeys.has(k));
  const panelId = `metric-group-${group.id}`;
  const subPills = [
    { id: "all", label: "All", count: group.keys.length },
    ...group.subgroups.map((s) => ({ id: s.id, label: s.label, count: s.keys.length })),
  ];

  return (
    <section
      className={`run-chart-group${group.noisy ? " run-chart-group-noisy" : ""}`}
      aria-label={/metrics$/i.test(group.label) ? group.label : `${group.label} metrics`}
      data-group-id={group.id}
    >
      <div className="run-section-header run-section-accordion">
        {U.accordionBtn(
          expanded,
          onToggle,
          <>
            <span className="metric-group-title">{group.label}</span>
            <span className="metric-group-count">
              {group.keys.length} {group.keys.length === 1 ? "key" : "keys"}
            </span>
            {!expanded && group.noisy && <span className="metric-group-hint">expand to load</span>}
          </>,
          { controls: panelId },
        )}
      </div>

      {expanded && (
        <div id={panelId} className="metric-group-body">
          {group.subgroups.length >= 2 && (
            <div className="metric-subgroup-bar" role="group" aria-label={`${group.label} subgroups`}>
              {subPills.map((sub) =>
                U.rb(
                  <>
                    {sub.label} <span className="metric-subgroup-count">{sub.count}</span>
                  </>,
                  () => onSelectSubgroup(sub.id),
                  `metric-subgroup-pill${resolvedSubgroup === sub.id ? " metric-subgroup-pill-active" : ""}`,
                  { key: sub.id, pressed: resolvedSubgroup === sub.id },
                ),
              )}
            </div>
          )}

          {allUnfetchedAndLoading ? (
            <U.LoadingState label="Loading metric series" />
          ) : (
            <div className={`run-chart-grid${density === 3 ? " run-chart-grid-dense" : ""}`}>
              {visibleKeys.map((key) => {
                const data = seriesByKey.get(key),
                  isPending = !data && (loadingKeys.has(key) || !fetchedKeys.has(key)),
                  latest = latestFiniteValue(data),
                  { prefix, leaf } = splitMetricKey(key);
                return (
                  <article className="run-chart-cell" key={key}>
                    <div className="chart-cell-heading">
                      <h4 title={key}>
                        {prefix && <span className="chart-key-prefix">{prefix}</span>}
                        <span className="chart-key-leaf">{leaf}</span>
                      </h4>
                      {latest !== null && (
                        <span className="chart-latest-value" title={`Latest finite value: ${latest}`}>
                          {formatChartValue(latest)}
                        </span>
                      )}
                    </div>
                    {data ? (
                      <>
                        {data.nonfinite > 0 && (
                          <p className="chart-warning">
                            {U.plural(data.nonfinite, "non-finite value")} logged and not drawn.
                          </p>
                        )}
                        <LazyLineChart series={data} x={x} smoothing={smoothing} />
                        <div className="chart-readout">
                          <span>{data.total.toLocaleString()} points</span>
                          {data.downsampled && <span>Downsampled, band shows min to max</span>}
                          {data.rank !== 0 && <span>Rank {data.rank}</span>}
                        </div>
                      </>
                    ) : isPending ? (
                      <div className="chart-empty" role="status">
                        Loading metric series
                      </div>
                    ) : (
                      <p className="run-panel-empty">No series returned for this key.</p>
                    )}
                  </article>
                );
              })}
            </div>
          )}

          {(remaining > 0 || visibleKeys.length > INITIAL_GROUP_PAGE_SIZE) && (
            <div className="metric-group-pagination">
              <span className="metric-pagination-status">
                Showing {visibleKeys.length.toLocaleString()} of {filteredKeys.length.toLocaleString()} charts
              </span>
              <div className="metric-pagination-actions">
                {remaining > 0 &&
                  U.btn(`Show +${Math.min(GROUP_PAGE_INCREMENT, remaining)} more`, () =>
                    onShowMore(visibleKeys.length + GROUP_PAGE_INCREMENT),
                  )}
                {remaining > GROUP_PAGE_INCREMENT &&
                  U.btn(`Show all (${filteredKeys.length})`, () => onShowMore(filteredKeys.length), { v: "g" })}
                {visibleKeys.length > INITIAL_GROUP_PAGE_SIZE &&
                  U.btn("Show fewer", () => onShowMore(INITIAL_GROUP_PAGE_SIZE), { v: "g" })}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
