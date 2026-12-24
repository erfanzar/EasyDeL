// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ArrowLeft, Eye, EyeOff, GitCompareArrows, X } from "lucide-react";
import { lazy, Suspense, useMemo, useState } from "react";
import type { CompareChartRun } from "../components/CompareLineChart";
import { MetaItem, RunStatus } from "../components/TrackingMeta";
import * as U from "../components/ui";
import { compareRunColor, formatChartValue, groupMetricKeys, splitMetricKey } from "../lib/metricGrouping";
import { useThemeMode } from "../lib/useThemeMode";
import type * as T from "../types";
import "../styles/analysis.css";

const CompareLineChart = lazy(() =>
  import("../components/CompareLineChart").then((m) => ({ default: m.CompareLineChart })),
);
const EMPTY_RUNS: CompareChartRun[] = [];

/** Same rule the plane uses to put a run in an experiment: explicit link, group, tags, then launch label. */
const matchesExperiment = (run: T.RunSummary, exp: T.ExperimentRecord) =>
  run.experiment_id === exp.id ||
  Boolean(exp.group_filter && run.group === exp.group_filter) ||
  (exp.tag_filter.length > 0 && exp.tag_filter.every((tag) => run.tags.includes(tag))) ||
  [exp.id, exp.name].includes(run.experiment?.trim() ?? "");

/** The one experiment every compared run belongs to. Several possible matches give none, not a guess. */
function sharedExperiment(runs: T.RunSummary[], experiments: T.ExperimentRecord[]) {
  if (!runs.length) return undefined;
  const linked = experiments.find((exp) => runs.every((run) => run.experiment_id === exp.id));
  if (linked) return linked;
  const matched = experiments.filter((exp) => runs.every((run) => matchesExperiment(run, exp)));
  return matched.length === 1 ? matched[0] : undefined;
}

export interface RunComparePageProps {
  runIds: string[];
  onChangeRunIds: (nextIds: string[]) => void;
  compareRuns: (input: T.RunCompareInput, signal: AbortSignal) => Promise<T.RunCompareResponse>;
  loadRuns: (signal: AbortSignal) => Promise<T.RunSummary[]>;
  /** Supplies the goal and baseline. Without it no metric is marked as better. */
  loadExperiments?: (signal: AbortSignal) => Promise<T.ExperimentRecord[]>;
  onBack: () => void;
  onOpenRun: (runId: string) => void;
  refreshRevision?: number;
}

export function RunComparePage(p: RunComparePageProps) {
  const { runIds, onChangeRunIds, compareRuns, loadRuns, loadExperiments, onBack, onOpenRun, refreshRevision = 0 } = p;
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
  const [chosenBaseline, setChosenBaseline] = useState<string | null>(null);
  const theme = useThemeMode();

  const idsSig = runIds.join(",");
  const allRunsRes = U.useQuery((s) => loadRuns(s), [loadRuns], { rev: refreshRevision });
  const cmpRes = U.useQuery(
    (s) => compareRuns({ runIds: idsSig ? idsSig.split(",") : [], x: st.x, points: 300 }, s),
    [idsSig, st.x, compareRuns],
    { enabled: runIds.length > 0, rev: refreshRevision, keep: true },
  );
  const expRes = U.useQuery((s) => loadExperiments!(s), [loadExperiments], {
    enabled: Boolean(loadExperiments),
    rev: refreshRevision,
    keep: true,
  });
  const base = runIds.length > 0 ? cmpRes.data : undefined;
  const comparedRuns = useMemo(() => base?.runs ?? [], [base]);
  const experiment = useMemo(() => sharedExperiment(comparedRuns, expRes.data ?? []), [comparedRuns, expRes.data]);
  const goalKey = experiment?.metric_key ?? null;
  const lowerIsBetter = experiment?.goal === "min";
  const goalLogged = Boolean(goalKey && base?.all_keys.includes(goalKey));
  // The plane picks a limited set of metrics by name, so the goal metric may need its own read.
  const extraKey = goalLogged && goalKey && !base?.selected_keys.includes(goalKey) ? goalKey : null;
  const goalRes = U.useQuery(
    (s) => compareRuns({ runIds: idsSig.split(","), keys: extraKey ? [extraKey] : undefined, x: st.x, points: 300 }, s),
    [idsSig, st.x, extraKey, compareRuns],
    { enabled: Boolean(extraKey), rev: refreshRevision, keep: true },
  );
  const data = useMemo(() => {
    const extra = goalRes.data;
    if (!base || !extraKey || !extra || extra.x !== base.x || !extra.selected_keys.includes(extraKey)) return base;
    return {
      ...base,
      selected_keys: [extraKey, ...base.selected_keys],
      series_by_key: { ...base.series_by_key, ...extra.series_by_key },
      metric_summary: [...extra.metric_summary, ...base.metric_summary],
    };
  }, [base, extraKey, goalRes.data]);
  const byId = (id: string | null | undefined) => comparedRuns.find((run) => run.run_id === id);
  const pinnedBaseline = byId(experiment?.pinned_baseline_run_id);
  const baseline = byId(chosenBaseline) ?? pinnedBaseline ?? comparedRuns[0];
  const baselineId = baseline?.run_id;
  const baselineSource = byId(chosenBaseline)
    ? "chosen on this page"
    : pinnedBaseline && experiment
      ? `set in ${experiment.name}`
      : "the first run listed";
  const goalNote =
    experiment && goalKey && !goalLogged
      ? `These runs have not logged ${goalKey}, the goal metric of ${experiment.name}, so no value is marked as better.`
      : experiment && goalKey
        ? `For ${goalKey}, ${lowerIsBetter ? "lower" : "higher"} is better. This is the goal of ${experiment.name}. Other metrics are not marked as better or worse.`
        : expRes.error
          ? "The experiment goal could not be loaded, so no value is marked as better."
          : loadExperiments && !expRes.data
            ? null
            : "No experiment goal covers all of these runs, so no value is marked as better.";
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
      (data?.metric_summary ?? [])
        .map((row) => {
          const isGoal = row.key === goalKey,
            baseLatest = baselineId ? (row.values[baselineId]?.latest ?? null) : null;
          let best: number | null = null;
          for (const r of isGoal ? comparedRuns : []) {
            const v = row.values[r.run_id]?.latest ?? null;
            if (v !== null && Number.isFinite(v) && (best === null || (lowerIsBetter ? v < best : v > best))) best = v;
          }
          return { row, isGoal, baseLatest, best };
        })
        .sort((a, b) => Number(b.isGoal) - Number(a.isGoal)),
    [data?.metric_summary, comparedRuns, goalKey, lowerIsBetter, baselineId],
  );

  const summaryCols = useMemo<U.DataColumn<(typeof summaryRows)[number]>[]>(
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
            {run.run_id === baselineId && (
              <>
                {" "}
                <span className="compare-baseline-tag">baseline</span>
              </>
            )}
          </>,
          ({ row, isGoal, baseLatest, best }) => {
            const e = row.values[run.run_id],
              latest = e?.latest ?? null,
              d = run.run_id !== baselineId && latest !== null && baseLatest !== null ? latest - baseLatest : null,
              won = best !== null && latest === best && comparedRuns.length > 1;
            return (
              <div className={U.cx("compare-metric-cell", won && "compare-cell-winner")}>
                <strong>{formatChartValue(latest)}</strong>
                {won && <span className="compare-best">Best latest value</span>}
                {d !== null &&
                  (isGoal ? (
                    U.deltaBadge(d, lowerIsBetter, "small")
                  ) : (
                    <small className="compare-delta">{`${d >= 0 ? "+" : ""}${formatChartValue(d, true)}`}</small>
                  ))}
                {e && (e.min !== null || e.max !== null) && (
                  <small className="compare-range">
                    {`min ${formatChartValue(e.min, true)}, max ${formatChartValue(e.max, true)}`}
                  </small>
                )}
              </div>
            );
          },
          "H:numeric",
        ),
      ),
    ],
    [comparedRuns, theme, baselineId, lowerIsBetter],
  );

  const configCols = useMemo<U.DataColumn<T.RunCompareResponse["config_diff"][number]>[]>(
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
          (row) => U.fmtJson(row.values[r.run_id], "-"),
          "monospace",
        ),
      ),
    ],
    [comparedRuns],
  );

  if (runIds.length > 0 && cmpRes.error) return <U.TrackingState error={cmpRes.error} onRetry={cmpRes.reload} />;

  return (
    <div className="page-stack">
      <div className="tracking-meta">
        {U.tb("All runs", onBack, "tracking-back", { icon: ArrowLeft })}
        <span>
          <GitCompareArrows size={12} aria-hidden="true" /> Comparing {U.plural(runIds.length, "run")}
        </span>
        {data && (
          <MetaItem label="Shared metrics">
            {data.common_keys.length} of {data.all_keys.length}
          </MetaItem>
        )}
        {U.refreshBtn("Refresh comparison", cmpRes.reload)}
      </div>

      <U.Panel className="compare-header-panel">
        <div className="compare-top-row">
          <h2 className="compare-legend-title">Runs</h2>
          <div className="compare-add-run">
            {U.srSel(
              "Add run to comparison",
              st.add,
              (id) => {
                if (id && !runIds.includes(id)) {
                  onChangeRunIds([...runIds, id]);
                  patch({ add: "" });
                }
              },
              [
                ["", addable.length ? "Add a run…" : "No other runs to add"],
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
                {run.owner && <span className="compare-run-owner">{run.owner}</span>}
                <RunStatus status={run.status} />
                {run.run_id === baselineId ? (
                  <span className="compare-baseline-tag">baseline</span>
                ) : (
                  U.tb("Use as baseline", () => setChosenBaseline(run.run_id), undefined, {
                    aria: `Use ${run.name} as baseline`,
                  })
                )}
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
        </div>
        {baseline && (
          <div className="compare-basis">
            <p>{`Baseline: ${baseline.name}, ${baselineSource}.`}</p>
            {goalNote && <p>{goalNote}</p>}
          </div>
        )}
      </U.Panel>

      {cmpRes.loading && !data ? (
        <U.LoadingState label="Loading comparison" />
      ) : !runIds.length ? (
        <U.Panel>
          {U.empty("No runs selected for comparison", "Add runs from the list above, or select rows on the Runs page.")}
        </U.Panel>
      ) : (
        data && (
          <>
            {U.region(
              {
                aria: "Results",
                cls: "data-panel",
                title: "Results",
                sub: `Latest value of each metric, with the difference from ${baseline?.name ?? "the baseline"}`,
              },
              U.tbl(summaryRows, summaryCols, ({ row }) => row.key, {
                cls: "compare-summary-table",
                empty: ["No metrics to compare", "These runs have not logged any scalar metrics."],
              }),
            )}

            {U.region(
              {
                aria: "Hyperparameter and config diff",
                cls: "data-panel",
                title: "Config",
                sub: "Config keys side by side for each run",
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
                empty: data.config_diff.length
                  ? ["All config keys match", "Clear “Only differences” to see them."]
                  : ["No config logged", "Pass config={...} to eyvan.track.start() to compare settings."],
              }),
            )}

            <section className="compare-charts" aria-label="Charts">
              <h2>Charts</h2>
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
                <U.Panel>
                  {U.empty(
                    "No matching metrics to overlay",
                    "Adjust the metric search or group filter to inspect shared series.",
                  )}
                </U.Panel>
              )}
            </section>
          </>
        )
      )}
    </div>
  );
}
