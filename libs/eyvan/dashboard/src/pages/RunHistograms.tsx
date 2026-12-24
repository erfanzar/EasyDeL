// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { LayoutGrid, Square } from "lucide-react";
import { useMemo, useState } from "react";
import { Heatmap } from "../components/Heatmap";
import { filterMetricGroups, groupHistogramKeys, splitMetricKey } from "../lib/metricGrouping";
import type * as T from "../types";
import * as U from "../components/ui";

export type HistogramLoader = (
  id: string,
  opts: T.RunHistogramsOptions,
  s: AbortSignal,
) => Promise<T.RunHistogramsResponse>;

export function RunHistogram(p: {
  runId: string;
  metricKey: string;
  x: string;
  loadHistograms: HistogramLoader;
  revision: number;
  onRetry: () => void;
}) {
  const { runId, metricKey, x, loadHistograms, revision, onRetry } = p;
  const res = U.useQuery(
    (s) => loadHistograms(runId, { key: metricKey, x, points: 200, bins: 64 }, s),
    [runId, metricKey, x, loadHistograms],
    { rev: revision, keep: false },
  );
  const gate = U.trackingGate(res, "Loading histograms", onRetry);
  if (gate) return gate;
  const data = res.data!;
  if (!data.columns.length || data.edges.length < 2)
    return U.empty("No histogram snapshots", "No data for this key and axis. Log distributions with run.histogram().");
  const nonfinite = data.columns.reduce((sum, column) => sum + column.nonfinite, 0);
  return (
    <>
      {nonfinite > 0 && (
        <p className="chart-warning">
          {U.plural(nonfinite, "non-finite value")} logged in these snapshots and not drawn.
        </p>
      )}
      <Heatmap key={`${runId}\0${metricKey}\0${x}`} data={data} />
      <div className="chart-readout">
        <span>{data.total.toLocaleString()} snapshots</span>
        {data.downsampled && <span>Showing {data.columns.length.toLocaleString()} of them</span>}
        {data.rank !== 0 && <span>Rank {data.rank}</span>}
      </div>
    </>
  );
}

export function RunHistograms(p: U.RunSubProps & { loadHistograms: HistogramLoader }) {
  const { run, loadHistograms, revision, onRetry } = p;
  const [st, patch] = U.usePatch({ sel: "", x: "step", q: "", cmp: null as string | null });
  const [expOv, setExpOv] = useState<Record<string, boolean>>({});
  const [limits, setLimits] = useState<Record<string, number>>({});

  const allGroups = useMemo(() => groupHistogramKeys(run.hist_keys ?? []), [run.hist_keys]);
  const { orderedKeys, byKey, byId } = useMemo(() => {
    const keys: string[] = [],
      kMap = new Map<string, (typeof allGroups)[number]>(),
      idMap = new Map<string, (typeof allGroups)[number]>();
    for (const g of allGroups) {
      idMap.set(g.id, g);
      for (const k of g.keys) {
        keys.push(k);
        kMap.set(k, g);
      }
    }
    return { orderedKeys: keys, byKey: kMap, byId: idMap };
  }, [allGroups]);
  const filtered = useMemo(() => filterMetricGroups(allGroups, st.q), [allGroups, st.q]);
  const axes = useMemo(() => [...new Set(["step", "time", ...run.axes])], [run.axes]);

  const key = byKey.has(st.sel) ? st.sel : orderedKeys[0];
  if (!key) return U.empty("No histograms yet", "Log distributions with run.histogram() to populate the heatmap.");

  const activeGroup = byKey.get(key) ?? allGroups[0],
    cmpGroup = st.cmp ? (byId.get(st.cmp) ?? null) : null;
  const comparing = Boolean(cmpGroup && cmpGroup.keys.length >= 2),
    canCompare = Boolean(activeGroup && activeGroup.keys.length >= 2 && activeGroup.keys.length <= 8);
  const searchActive = st.q.trim().length > 0,
    matched = filtered.reduce((s, g) => s + g.keys.length, 0);
  const showSidebar = allGroups.length > 1 || orderedKeys.length > 6;
  const pickKey = (sel: string) => patch({ sel, cmp: null });
  const stageKeys = comparing && cmpGroup ? cmpGroup.keys : [key];

  return (
    <div className="page-stack">
      <div className="tracking-toolbar charts-toolbar">
        <div className="charts-toolbar-controls">
          {U.sel("Key", key, pickKey, undefined, {
            aria: "Histogram key",
            ch: allGroups.map((g) => (
              <optgroup key={g.id} label={`${g.label} (${g.keys.length})`}>
                {g.keys.map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </optgroup>
            )),
          })}
          {U.sel("X axis", st.x, (x) => patch({ x }), axes, { aria: "Histogram X axis" })}
          {canCompare &&
            activeGroup &&
            U.btn(
              comparing && cmpGroup?.id === activeGroup.id
                ? "Single view"
                : `Compare ${activeGroup.label} (${activeGroup.keys.length})`,
              () => patch((prev) => ({ cmp: prev.cmp === activeGroup.id ? null : activeGroup.id })),
              {
                icon: comparing && cmpGroup?.id === activeGroup.id ? Square : LayoutGrid,
                cls: comparing && cmpGroup?.id === activeGroup.id ? "dock-toggle-active" : undefined,
              },
            )}
        </div>
        <span>
          {U.plural(orderedKeys.length, "distribution")} in {U.plural(allGroups.length, "group")}
        </span>
      </div>

      <div className={`histogram-layout${showSidebar ? " histogram-layout-split" : ""}`}>
        {showSidebar && (
          <aside className="histogram-browser" aria-label="Histogram distributions">
            <div className="histogram-browser-search">
              {U.clearSearch(
                st.q,
                (q) => patch({ q }),
                "Filter histograms",
                "Clear histogram filter",
                "Filter distributions…",
              )}
              <span className="histogram-browser-count">
                {searchActive ? `${matched} / ${orderedKeys.length}` : `${orderedKeys.length} keys`}
              </span>
            </div>
            {filtered.length ? (
              <div className="histogram-group-list">
                {filtered.map((g) => {
                  const open = searchActive || (expOv[g.id] ?? g.defaultExpanded),
                    limit = limits[g.id] ?? 24,
                    vis = g.keys.slice(0, limit),
                    hidden = g.keys.length - vis.length;
                  return (
                    <div key={g.id} className="histogram-group" data-hist-group={g.id}>
                      {U.accordionBtn(
                        open,
                        () => setExpOv((o) => ({ ...o, [g.id]: !open })),
                        <>
                          <span className="histogram-group-label">{g.label}</span>
                          <span className="histogram-group-count">{g.keys.length}</span>
                        </>,
                        { cls: "histogram-group-toggle", size: 13 },
                      )}
                      {open && (
                        <div className="histogram-key-list">
                          {vis.map((k) => {
                            const { prefix, leaf } = splitMetricKey(k),
                              active = !comparing && k === key;
                            return U.rb(
                              <>
                                {prefix && <span className="chart-key-prefix">{prefix}</span>}
                                <span className="chart-key-leaf">{leaf}</span>
                              </>,
                              () => pickKey(k),
                              `histogram-key-item${active ? " histogram-key-item-active" : ""}`,
                              { key: k, pressed: active, title: k },
                            );
                          })}
                          {hidden > 0 &&
                            U.rb(
                              `Show +${Math.min(48, hidden)} more (${hidden} remaining)`,
                              () => setLimits((o) => ({ ...o, [g.id]: limit + 48 })),
                              "histogram-show-more",
                            )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="run-panel-empty">No matching distributions.</p>
            )}
          </aside>
        )}

        <div className="histogram-stage">
          <div className={comparing ? "run-chart-grid" : undefined}>
            {stageKeys.map((k) =>
              U.chartCell(
                "",
                k,
                "64 bins",
                <RunHistogram
                  runId={run.run_id}
                  metricKey={k}
                  x={st.x}
                  loadHistograms={loadHistograms}
                  revision={revision}
                  onRetry={onRetry}
                />,
                { cls: "histogram-panel", as: "section", key: k, titleAttr: k },
              ),
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
