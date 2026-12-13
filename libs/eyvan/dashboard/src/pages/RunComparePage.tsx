// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ArrowLeft, Eye, EyeOff, GitCompareArrows, Plus, X } from "lucide-react";
import { lazy, Suspense, useMemo, useState } from "react";
import type { CompareChartRun } from "../components/CompareLineChart";
import { LoadingState } from "../components/PageState";
import { TrackingState } from "../components/TrackingState";
import { Panel, type DataColumn } from "../components/ui";
import { compareRunColor } from "../lib/comparePalette";
import { formatChartValue, groupMetricKeys, splitMetricKey } from "../lib/metricGrouping";
import { usePolledResource } from "../lib/usePolledResource";
import { useThemeMode } from "../lib/useThemeMode";
import type * as T from "../types";
import * as U from "../components/ui";

const CompareLineChart = lazy(() =>
  import("../components/CompareLineChart").then((m) => ({ default: m.CompareLineChart })),
);
const EMPTY_RUNS: CompareChartRun[] = [];
const LOWER_BETTER = "loss error kl perplexity ppl latency step_time bpb".split(" ");
const isLower = (k: string) => {
  const lo = k.toLowerCase();
  return LOWER_BETTER.some((t) => lo.includes(t));
};

export interface RunComparePageProps {
  runIds: string[];
  onChangeRunIds: (nextIds: string[]) => void;
  compareRuns: (input: T.RunCompareInput, signal: AbortSignal) => Promise<T.RunCompareResponse>;
  loadRuns: (signal: AbortSignal) => Promise<T.RunSummary[]>;
  onBack: () => void;
  onOpenRun: (runId: string) => void;
  refreshRevision?: number;
}

export function RunComparePage(p: RunComparePageProps) {
  const { runIds, onChangeRunIds, compareRuns, loadRuns, onBack, onOpenRun, refreshRevision = 0 } = p;
  const [st, patch] = U.usePatch({
    x: "step",
    smoothing: 0,
    q: "",
    grp: "all",
    onlyDiffs: null as boolean | null,
    add: "",
  });
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({});
  const [hidden, setHidden] = useState<Set<string>>(() => new Set());
  const theme = useThemeMode();

  const idsSig = runIds.join(",");
  const allRunsRes = usePolledResource(loadRuns, { refreshRevision });
  const cmpRes = U.useQuery(
    (s) => compareRuns({ runIds: idsSig ? idsSig.split(",") : [], x: st.x, points: 300 }, s),
    [idsSig, st.x, compareRuns],
    { enabled: runIds.length > 0, rev: refreshRevision, keep: true },
  );
  const data = runIds.length > 0 ? cmpRes.data : undefined;

  const comparedRuns = useMemo(() => data?.runs ?? [], [data]);
  const chartRunsByKey = useMemo(() => {
    const map = new Map<string, CompareChartRun[]>();
    if (!data) return map;
    const idxBy = new Map(comparedRuns.map((r, i) => [r.run_id, i]));
    for (const key of data.selected_keys) {
      const byRun = data.series_by_key[key] ?? {};
      map.set(
        key,
        comparedRuns
          .filter((r) => Boolean(byRun[r.run_id]))
          .map((r) => ({
            runId: r.run_id,
            label: r.name,
            colorIndex: idxBy.get(r.run_id) ?? 0,
            series: byRun[r.run_id],
            visible: !hidden.has(r.run_id),
          })),
      );
    }
    return map;
  }, [data, comparedRuns, hidden]);

  const metricGroups = useMemo(() => groupMetricKeys(data?.selected_keys ?? []), [data?.selected_keys]);
  const visibleGroups = useMemo(() => {
    const q = st.q.trim().toLowerCase();
    return metricGroups
      .filter((g) => st.grp === "all" || g.id === st.grp)
      .map((g) => ({ ...g, keys: q ? g.keys.filter((k) => k.toLowerCase().includes(q)) : g.keys }))
      .filter((g) => g.keys.length > 0);
  }, [metricGroups, st.grp, st.q]);

  const addable = useMemo(() => {
    const s = new Set(runIds);
    return (allRunsRes.data ?? []).filter((r) => !s.has(r.run_id));
  }, [allRunsRes.data, runIds]);
  const showOnlyDiffs = st.onlyDiffs ?? Boolean(data?.config_diff.some((r) => r.differs));
  const visibleConfig = useMemo(
    () => (data?.config_diff ?? []).filter((r) => !showOnlyDiffs || r.differs),
    [data?.config_diff, showOnlyDiffs],
  );

  const summaryRows = useMemo(
    () =>
      (data?.metric_summary ?? []).map((row) => {
        const lower = isLower(row.key),
          baseId = comparedRuns[0]?.run_id,
          baseLatest = baseId ? (row.values[baseId]?.latest ?? null) : null;
        let winner: string | null = null,
          best: number | null = null;
        for (const r of comparedRuns) {
          const v = row.values[r.run_id]?.latest ?? null;
          if (v !== null && Number.isFinite(v) && (best === null || (lower ? v < best : v > best))) {
            best = v;
            winner = r.run_id;
          }
        }
        return { row, lower, baseLatest, winner };
      }),
    [data?.metric_summary, comparedRuns],
  );

  const summaryCols = useMemo<DataColumn<(typeof summaryRows)[number]>[]>(
    () => [
      U.col("key", "Metric", ({ row }) => row.key, "monospace"),
      ...comparedRuns.map((run, idx) =>
        U.col<(typeof summaryRows)[number]>(
          run.run_id,
          <>
            <span
              className="compare-run-swatch compare-swatch-inline"
              style={{ background: compareRunColor(idx, theme) }}
              aria-hidden="true"
            />
            {run.name}
          </>,
          ({ row, lower, baseLatest, winner }) => {
            const e = row.values[run.run_id],
              latest = e?.latest ?? null,
              d = idx > 0 && latest !== null && baseLatest !== null ? latest - baseLatest : null;
            return (
              <div
                className={`compare-metric-cell${winner === run.run_id && comparedRuns.length > 1 ? " compare-cell-winner" : ""}`}
              >
                <strong>{formatChartValue(latest)}</strong>
                {d !== null && U.deltaBadge(d, lower, "small")}
                {e && (e.min !== null || e.max !== null) && (
                  <small className="compare-range">
                    [{formatChartValue(e.min, true)}..{formatChartValue(e.max, true)}]
                  </small>
                )}
              </div>
            );
          },
          "H:numeric",
        ),
      ),
    ],
    [comparedRuns, theme],
  );

  const configCols = useMemo<DataColumn<T.RunCompareResponse["config_diff"][number]>[]>(
    () => [
      U.col(
        "key",
        "Config key",
        (r) => (
          <>
            {r.key}
            {r.differs && <span className="compare-diff-pill">diff</span>}
          </>
        ),
        "monospace",
      ),
      ...comparedRuns.map((r) =>
        U.col<T.RunCompareResponse["config_diff"][number]>(
          r.run_id,
          r.name,
          (row) => U.fmtJson(row.values[r.run_id], "—"),
          "monospace",
        ),
      ),
    ],
    [comparedRuns],
  );

  if (runIds.length > 0 && cmpRes.error) return <TrackingState error={cmpRes.error} onRetry={cmpRes.reload} />;

  return (
    <div className="page-stack">
      <div className="tracking-meta">
        <span>
          <GitCompareArrows size={12} aria-hidden="true" /> Multi-run comparison
        </span>
        <span>{runIds.length} selected</span>
        {data && (
          <span>
            {data.common_keys.length} common / {data.all_keys.length} total keys
          </span>
        )}
        {U.refreshBtn("Refresh comparison", cmpRes.reload)}
      </div>

      <Panel className="compare-header-panel">
        <div className="compare-top-row">
          {U.tb("All runs", onBack, undefined, { icon: ArrowLeft })}
          <div className="compare-add-run">
            {U.fsel(
              "Add run to comparison",
              st.add,
              (id) => {
                if (id && !runIds.includes(id)) {
                  onChangeRunIds([...runIds, id]);
                  patch({ add: "" });
                }
              },
              [
                ["", addable.length ? "+ Add run…" : "No other runs available"],
                ...addable.map((r) => [r.run_id, `${r.name}${r.owner ? ` (${r.owner})` : ""}`] as const),
              ],
              !addable.length,
            )}
          </div>
        </div>
        <div className="compare-run-chips" role="list" aria-label="Compared runs">
          {comparedRuns.map((run, idx) => {
            const isHid = hidden.has(run.run_id);
            return (
              <div
                key={run.run_id}
                role="listitem"
                className={`compare-run-chip${isHid ? " compare-run-chip-hidden" : ""}`}
              >
                <span
                  className="compare-run-swatch"
                  style={{ background: compareRunColor(idx, theme) }}
                  aria-hidden="true"
                />
                {U.tb(run.name, () => onOpenRun(run.run_id), "compare-run-link", { title: `Open ${run.name}` })}
                {idx === 0 && <span className="compare-baseline-tag">baseline</span>}
                {run.owner && <span className="collab-owner-pill">{run.owner}</span>}
                <U.RunStatusBadge status={run.status} />
                {U.btn(null, () => setHidden((s) => U.toggleSet(s, run.run_id)), {
                  v: "i",
                  cls: "icon-button-small",
                  icon: isHid ? EyeOff : Eye,
                  aria: isHid ? `Show ${run.name} on charts` : `Hide ${run.name} on charts`,
                  pressed: !isHid,
                  title: isHid ? "Show series" : "Hide series",
                })}
                {U.btn(null, () => onChangeRunIds(runIds.filter((id) => id !== run.run_id)), {
                  v: "i",
                  cls: "icon-button-small",
                  icon: X,
                  aria: `Remove ${run.name} from comparison`,
                  title: "Remove run",
                })}
              </div>
            );
          })}
          {!comparedRuns.length && !cmpRes.loading && (
            <p className="panel-note">
              <Plus size={12} aria-hidden="true" /> Select at least two runs from the dropdown above or from the Runs
              table to compare curves, metrics, and hyperparameters.
            </p>
          )}
        </div>
      </Panel>

      {cmpRes.loading && !data ? (
        <LoadingState label="Loading comparison" />
      ) : !runIds.length ? (
        <Panel>
          {U.empty(
            "No runs selected for comparison",
            "Pick runs from the dropdown above or check multiple rows on the Runs page.",
          )}
        </Panel>
      ) : (
        data && (
          <>
            <div className="tracking-toolbar charts-toolbar">
              <div className="charts-search-wrap">
                {U.searchBox(
                  st.q,
                  (q) => patch({ q }),
                  "Filter compared metrics",
                  "Filter metric keys…",
                  "search-field charts-search-field",
                )}
                {U.segmented(
                  "Metric group filters",
                  st.grp,
                  (grp) => patch({ grp }),
                  [
                    [
                      "all",
                      <>
                        All <span className="metric-subgroup-count">{data.selected_keys.length}</span>
                      </>,
                    ],
                    ...metricGroups.map(
                      (g) =>
                        [
                          g.id,
                          <>
                            {g.label} <span className="metric-subgroup-count">{g.keys.length}</span>
                          </>,
                        ] as const,
                    ),
                  ],
                  { cls: "compare-group-chips", itemCls: "metric-subgroup-pill", act: "metric-subgroup-pill-active" },
                )}
              </div>
              <div className="charts-toolbar-controls">
                {U.sel("X axis", st.x, (x) => patch({ x }), ["step", "time"], { aria: "Comparison X axis" })}
                {U.emaRange(st.smoothing, (smoothing) => patch({ smoothing }), "Comparison EMA smoothing")}
              </div>
            </div>

            {visibleGroups.length ? (
              <div className="metric-groups-stack">
                {visibleGroups.map((group) => {
                  const open = !collapsed[group.id];
                  return (
                    <section
                      key={group.id}
                      className="run-chart-group"
                      aria-label={`${group.label} compared metrics`}
                      data-compare-group={group.id}
                    >
                      <div className="run-section-header run-section-accordion">
                        {U.accordionBtn(open, () => setCollapsed((c) => ({ ...c, [group.id]: open })), group.label, {
                          count: U.plural(group.keys.length, "key"),
                        })}
                      </div>
                      {open && (
                        <div className="metric-group-body">
                          <div className="run-chart-grid">
                            {group.keys.map((key) => {
                              const { prefix, leaf } = splitMetricKey(key),
                                runsForKey = chartRunsByKey.get(key) ?? EMPTY_RUNS;
                              return U.chartCell(
                                "",
                                <>
                                  {prefix && <span className="chart-key-prefix">{prefix}</span>}
                                  <span className="chart-key-leaf">{leaf}</span>
                                </>,
                                `${runsForKey.length} runs`,
                                <Suspense fallback={<div className="chart-empty">Loading chart…</div>}>
                                  <CompareLineChart
                                    metricKey={key}
                                    runs={runsForKey}
                                    x={st.x}
                                    smoothing={st.smoothing}
                                  />
                                </Suspense>,
                                { key, titleAttr: key, metaCls: "chart-mode-tag" },
                              );
                            })}
                          </div>
                        </div>
                      )}
                    </section>
                  );
                })}
              </div>
            ) : (
              <Panel>
                {U.empty(
                  "No matching metrics to overlay",
                  "Adjust the metric search or group filter to inspect shared series.",
                )}
              </Panel>
            )}

            {U.region(
              {
                aria: "Metrics breakdown and delta",
                cls: "data-panel",
                title: "Metrics breakdown & delta",
                sub: `Latest, min, and max values compared against ${comparedRuns[0]?.name ?? "baseline"}`,
              },
              U.tbl(summaryRows, summaryCols, ({ row }) => row.key, {
                cls: "compare-summary-table",
                empty: ["No scalar summary available", "Selected runs have not logged scalar metrics."],
              }),
            )}

            {U.region(
              {
                aria: "Hyperparameter and config diff",
                cls: "data-panel",
                title: "Hyperparameter & config diff",
                sub: "Flattened configuration keys side-by-side across compared runs",
                actions: (
                  <label className="compare-diff-toggle">
                    <input
                      type="checkbox"
                      checked={showOnlyDiffs}
                      onChange={(e) => patch({ onlyDiffs: e.target.checked })}
                    />
                    <span>Only differences</span>
                  </label>
                ),
              },
              U.tbl(visibleConfig, configCols, (r) => r.key, {
                rowCls: (r) => (r.differs ? "compare-config-diff-row" : undefined),
                cls: "compare-config-table",
                empty:
                  showOnlyDiffs && data.config_diff.length
                    ? ["All config keys match", "Uncheck “Only differences” to inspect identical hyperparameters."]
                    : ["No config logged", "Pass config={...} to eyvan.track.start() to compare hyperparameters."],
              }),
            )}
          </>
        )
      )}
    </div>
  );
}
