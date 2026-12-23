// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { useMemo } from "react";
import { LazyLineChart } from "../components/charts/LazyLineChart";
import * as U from "../components/ui";
import type * as T from "../types";
import { RunHistogram, type HistogramLoader } from "./RunHistograms";

export interface EpisodeLoaders {
  loadEpisodes: (id: string, opts: T.RunEpisodesOptions, s: AbortSignal) => Promise<T.RunEpisodesResponse>;
  loadEpisodeCurve: (id: string, opts: T.EpisodeCurveOptions, s: AbortSignal) => Promise<T.EpisodeCurveResponse>;
  loadEpisodeBreakdown: (
    id: string,
    opts: T.EpisodeBreakdownOptions,
    s: AbortSignal,
  ) => Promise<T.EpisodeBreakdownResponse>;
}

const PAGE = 50;
const fmt = (v: number | null | undefined, d = 1) => U.fmtNum(v, d, "unknown");
const pct = (v: number | null) => U.fmtPct(v, 1, "unknown");
const median = (vals: number[]) => {
  if (!vals.length) return null;
  const s = [...vals].sort((a, b) => a - b);
  return (s[Math.floor((s.length - 1) / 2)] + s[Math.ceil((s.length - 1) / 2)]) / 2;
};

function EpisodeChart({ curve, dots }: { curve: T.EpisodeCurveResponse; dots?: Array<[number, number]> }) {
  const series = useMemo(
    () =>
      U.mkSeries(
        `episode/${curve.metric}`,
        curve.buckets.map((b) => [b.x, b.p50, b.p5, b.p95]),
        { total: curve.total, nonfinite: curve.nonfinite, downsampled: true },
      ),
    [curve],
  );
  return (
    <>
      {curve.nonfinite > 0 && (
        <p className="chart-warning">{U.plural(curve.nonfinite, "non-finite value")} logged and not drawn.</p>
      )}
      <LazyLineChart series={series} percentiles={curve.buckets} dots={dots} x={curve.x} smoothing={0} />
      <div className="chart-readout">
        <span>{U.plural(curve.total, "episode")}</span>
        <span>Line: median</span>
        <span>Inner band: p25 to p75</span>
        <span>Outer band: p5 to p95</span>
        {dots && <span className="eval-legend">● Eval</span>}
      </div>
    </>
  );
}

const EVAL_COLS: U.DataColumn<T.EpisodeBreakdownResponse["evals"][number]>[] = [
  U.col("ckpt", "Checkpoint", (e) => e.checkpoint ?? "unlabelled"),
  U.col("step", "Step", (e) => fmt(e.step, 0), "numeric"),
  U.col("pol", "Policy version", (e) => fmt(e.policy_version, 0), "numeric"),
  U.col("cnt", "Episodes", (e) => e.count, "numeric"),
  U.col(
    "ret",
    "Return ± std",
    (e) => (
      <>
        {fmt(e.mean_return)} <span className="unknown-value">± {fmt(e.std_return)}</span>
      </>
    ),
    "numeric",
  ),
  U.col("ok", "Success", (e) => (
    <div className="eval-success">
      {e.success_rate !== null && (
        <span className="eval-progress">
          <i style={{ width: `${Math.max(0, Math.min(100, e.success_rate * 100))}%` }} />
        </span>
      )}
      {pct(e.success_rate)}
    </div>
  )),
  U.col("len", "Length", (e) => fmt(e.mean_length, 0), "numeric"),
  U.col("best", "Best", (e) => e.best && <span className="eval-star">★ best</span>),
];

const BASE_EP_COLS: U.DataColumn<T.RunEpisode>[] = [
  U.col("step", "Step", (e) => fmt(e.step, 0), "numeric"),
  U.col("kind", "Kind", (e) => e.kind),
  U.col("actor", "Actor", (e) => e.actor ?? "unknown"),
  U.col("env", "Environment", (e) => e.env ?? "unknown"),
  U.col("ret", "Return", (e) => (typeof e.ret === "number" ? fmt(e.ret) : e.ret), "numeric"),
  U.col("len", "Length", (e) => fmt(e.length, 0), "numeric"),
  U.col("ok", "Success", (e) => (e.success === null ? "unknown" : e.success ? "yes" : "no")),
  U.col("att", "Attempt / rank", (e) => `${e.attempt} / ${e.rank}`),
  U.col("rep", "Replay", (e) => (e.replayed ? "replayed" : "-")),
];

const EXTRA_EP_COL = U.col<T.RunEpisode>("extra", "Details", (ep) => {
  const entries = Object.entries(ep.extra ?? {});
  return (
    <div className="reward-pills">
      {entries.length
        ? entries.map(([k, v]) => (
            <span key={k} className="run-tag">
              {k} {typeof v === "number" ? fmt(v, 3) : String(v)}
            </span>
          ))
        : U.DASH}
    </div>
  );
});

export function RunEpisodes(p: EpisodeLoaders & U.RunSubProps & { loadHistograms?: HistogramLoader }) {
  const { run, loadEpisodes, loadEpisodeCurve, loadEpisodeBreakdown, loadHistograms, revision, onRetry } = p;
  const [st, patch] = U.usePatch({ kind: "train" as T.EpisodeKind, env: "", x: "step", replayed: false, offset: 0 });

  const res = U.useQuery(
    async (s) => {
      const opts = { kind: st.kind, x: st.x, points: 200, ...(st.env ? { env: st.env } : {}) };
      const [returns, lengths, breakdown, list, evals] = await Promise.all([
        loadEpisodeCurve(run.run_id, { ...opts, metric: "return" }, s),
        loadEpisodeCurve(run.run_id, { ...opts, metric: "length" }, s),
        loadEpisodeBreakdown(run.run_id, { kind: st.kind, last: 200 }, s),
        loadEpisodes(
          run.run_id,
          {
            kind: st.kind,
            ...(st.env ? { env: st.env } : {}),
            limit: PAGE,
            ...(st.offset > 0 ? { offset: st.offset } : {}),
            includeReplayed: st.replayed,
          },
          s,
        ),
        st.x !== "step" && st.x !== "time" && !st.env
          ? loadEpisodes(run.run_id, { kind: "eval", limit: 1000 }, s)
          : Promise.resolve({ episodes: [] as T.RunEpisode[] }),
      ]);
      return { returns, lengths, breakdown, list, evalEpisodes: evals.episodes };
    },
    [run.run_id, st.kind, st.env, st.x, st.replayed, st.offset, loadEpisodes, loadEpisodeCurve, loadEpisodeBreakdown],
    { rev: revision, keep: false },
  );

  const axes = useMemo(() => [...new Set(["step", "time", ...(run.episode_axes ?? [])])], [run.episode_axes]);
  const derived = useMemo(() => {
    if (!res.data) return null;
    const { breakdown, evalEpisodes, list } = res.data;
    const vals = breakdown.actors.flatMap((a) => (a.mean_return === null ? [] : [a.mean_return]));
    const med = median(vals),
      low = vals.length ? Math.min(...vals) : null,
      high = vals.length ? Math.max(...vals) : null;
    const isOut = (v: number | null) => v !== null && med !== null && v < med - Math.max(3, Math.abs(med) * 0.25);
    const byCkpt = new Map<string, T.RunEpisode>(),
      byPol = new Map<number, T.RunEpisode>(),
      byStep = new Map<number, T.RunEpisode>();
    if (!st.env && st.x !== "step" && st.x !== "time") {
      for (const ep of evalEpisodes) {
        if (ep.replayed) continue;
        if (ep.checkpoint !== null && !byCkpt.has(ep.checkpoint)) byCkpt.set(ep.checkpoint, ep);
        if (ep.policy_version !== null && !byPol.has(ep.policy_version)) byPol.set(ep.policy_version, ep);
        if (ep.step !== null && !byStep.has(ep.step)) byStep.set(ep.step, ep);
      }
    }
    const dots: Array<[number, number]> = st.env
      ? []
      : breakdown.evals.flatMap((ev) => {
          const rec =
            st.x === "step" || st.x === "time"
              ? undefined
              : ev.checkpoint !== null
                ? byCkpt.get(ev.checkpoint)
                : ev.policy_version !== null
                  ? byPol.get(ev.policy_version)
                  : ev.step !== null
                    ? byStep.get(ev.step)
                    : undefined;
          const vx = st.x === "step" ? ev.step : st.x === "time" ? ev.first_t : rec?.x[st.x];
          return vx != null && Number.isFinite(vx) && ev.mean_return !== null ? [[vx, ev.mean_return]] : [];
        });
    const rows = list.episodes.filter((ep) => st.replayed || !ep.replayed).slice(0, PAGE);
    return {
      low,
      high,
      isOut,
      outliers: breakdown.actors.filter((a) => isOut(a.mean_return)),
      dots,
      rows,
      hasExtra: rows.some((ep) => ep.extra && Object.keys(ep.extra).length > 0),
    };
  }, [res.data, st.env, st.x, st.replayed]);

  const epCols = useMemo(
    () => (derived?.hasExtra ? [...BASE_EP_COLS, EXTRA_EP_COL] : BASE_EP_COLS),
    [derived?.hasExtra],
  );
  const filters = (
    <div className="tracking-toolbar">
      {U.sel("Kind", st.kind, (v) => patch({ kind: v as T.EpisodeKind, offset: 0 }), ["train", "eval"], {
        aria: "Episode kind",
      })}
      {U.sel(
        "Environment",
        st.env,
        (env) => patch({ env, offset: 0 }),
        [["", "All environments"], ...(run.envs ?? [])],
        {
          aria: "Episode environment",
        },
      )}
      {U.sel("X axis", st.x, (x) => patch({ x }), axes, { aria: "Episode X axis" })}
    </div>
  );

  const gate = U.trackingGate(res, "Loading episodes", onRetry);
  if (gate || !derived)
    return (
      <>
        {filters}
        {gate}
      </>
    );

  const { breakdown, returns, lengths, list } = res.data!,
    { low, high, isOut, outliers, dots, rows } = derived;
  const replayed = Math.max(returns.replayed_excluded, lengths.replayed_excluded, breakdown.replayed_excluded);
  const histKey = run.hist_keys?.find((k) => k.includes("advantage")),
    maxLag = Math.max(1, ...breakdown.lag.counts);
  const empty = !returns.total && !lengths.total && !list.total && !breakdown.actors.length && !breakdown.evals.length;

  return (
    <div className="page-stack">
      {filters}
      {replayed > 0 && (
        <p className="episode-note">
          {replayed.toLocaleString()} replayed episodes excluded from aggregates. Newer attempts win; original records
          are retained.
        </p>
      )}
      {empty ? (
        U.empty("No episodes yet", "Log train and eval outcomes with run.episode() to populate this view.")
      ) : (
        <>
          <div className="run-section-header">
            <h3>Episodes</h3>
            <span>
              {st.env || "All environments"}, {st.kind}
            </span>
          </div>
          <div className="run-chart-grid episode-grid">
            {U.chartCell(
              "",
              "episode/return",
              st.kind,
              <>
                <EpisodeChart curve={returns} dots={dots} />
                {st.x !== "step" && st.x !== "time" && breakdown.evals.length > dots.length && !st.env && (
                  <p className="episode-note">
                    {breakdown.evals.length - dots.length} eval checkpoints lack a logged {st.x} value in the latest
                    1,000 eval episodes; omitted from the overlay.
                  </p>
                )}
                {st.env && (
                  <p className="episode-note">
                    Eval overlay omitted for environment-filtered curves; checkpoint aggregates below cover all
                    environments.
                  </p>
                )}
              </>,
              { cls: "episode-return" },
            )}
            {U.chartCell(
              "",
              "Actors",
              "Last 200 episodes each",
              <>
                <p className="episode-note">
                  {st.kind === "eval" ? "Eval" : "Train"} episodes, all environments. A stronger colour means a higher
                  return.
                </p>
                {breakdown.actors.length ? (
                  <div className="actor-tiles">
                    {breakdown.actors.map((a) => {
                      const warn = isOut(a.mean_return);
                      const tint =
                        a.mean_return === null || low === null || high === null
                          ? 0
                          : high === low
                            ? 45
                            : 10 + ((a.mean_return - low) / (high - low)) * 60;
                      const title = `Actor ${a.actor ?? "unknown"}, return ${fmt(a.mean_return)}, lag ${fmt(a.mean_lag)}, length ${fmt(a.mean_length)}, ${a.window} episodes, success ${pct(a.success_rate)}${warn ? ", unusually low return" : ""}`;
                      return (
                        <div
                          key={a.actor ?? "null"}
                          data-testid="actor-tile"
                          tabIndex={0}
                          title={title}
                          aria-label={title}
                          className={`actor-tile${warn ? " actor-outlier" : ""}`}
                          style={{ background: `color-mix(in srgb, var(--accent) ${tint}%, transparent)` }}
                        >
                          <span className="actor-tile-label">{a.actor ?? "?"}</span>
                          {warn && (
                            <span className="actor-tile-flag" aria-hidden="true">
                              !
                            </span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="run-panel-empty">No actor statistics.</p>
                )}
                {outliers.map((a) => (
                  <div className="chart-readout actor-warning" key={a.actor ?? "null"}>
                    <strong>Actor {a.actor ?? "unknown"}: unusually low return</strong>
                    <span>Return {fmt(a.mean_return)}</span>
                    <span>Lag {fmt(a.mean_lag)}</span>
                  </div>
                ))}
              </>,
              { aria: "Actors" },
            )}
            {U.chartCell("", "episode/length", "steps / turns", <EpisodeChart curve={lengths} />)}
            {histKey &&
              loadHistograms &&
              U.chartCell(
                "",
                histKey,
                "Distribution over time",
                <RunHistogram
                  runId={run.run_id}
                  metricKey={histKey}
                  x={st.x}
                  loadHistograms={loadHistograms}
                  revision={revision}
                  onRetry={onRetry}
                />,
              )}
            {U.chartCell(
              "",
              "Actor lag",
              "Learner version minus policy version",
              <>
                {breakdown.lag.count ? (
                  <>
                    <div
                      className="lag-bars"
                      role="img"
                      aria-label="Actor policy lag, train episodes across all environments"
                    >
                      {breakdown.lag.counts.map((c, i) => (
                        <div
                          key={i}
                          className="lag-column"
                          title={`Lag ${i}: ${c} episodes (${pct(c / breakdown.lag.count)})`}
                        >
                          <span>{fmt(c, 0)}</span>
                          <i
                            data-testid="lag-bar"
                            className={i >= 4 ? "lag-warning" : ""}
                            style={{ height: `${c > 0 ? Math.max(2, (c / maxLag) * 110) : 0}px` }}
                          />
                          <span>{i}</span>
                        </div>
                      ))}
                    </div>
                    <div className="chart-readout">
                      <span className="actor-warning">≥16: {breakdown.lag.over}</span>
                      <span>Negative: {breakdown.lag.negative}</span>
                      <span>p50 {fmt(breakdown.lag.p50)}</span>
                      <span>p95 {fmt(breakdown.lag.p95)}</span>
                      <span>max {fmt(breakdown.lag.max)}</span>
                    </div>
                  </>
                ) : (
                  <p className="run-panel-empty">No paired policy / learner versions logged.</p>
                )}
                <p className="episode-note">
                  Train episodes, all environments. Marked as a warning at 4 or more versions behind.
                </p>
              </>,
            )}
            {U.chartCell(
              "",
              "Eval by checkpoint",
              "All environments",
              breakdown.evals.length ? (
                U.tbl(breakdown.evals, EVAL_COLS, (e, i) => `${e.checkpoint}-${e.policy_version}-${e.step}-${i}`, {
                  rowCls: (e) => (e.best ? "eval-best" : undefined),
                  cls: "eval-table",
                })
              ) : (
                <p className="run-panel-empty">No eval checkpoints yet.</p>
              ),
              { cls: "episode-wide", aria: "Eval checkpoints", as: "section" },
            )}
          </div>
        </>
      )}

      {U.region(
        {
          aria: "Latest episodes",
          cls: "data-panel",
          title: "Latest episodes",
          actions: (
            <label className="replayed-toggle">
              <input
                type="checkbox"
                checked={st.replayed}
                onChange={(e) => patch({ replayed: e.target.checked, offset: 0 })}
              />
              Include replayed episodes
            </label>
          ),
        },
        <>
          {rows.length ? (
            U.tbl(rows, epCols, (ep, i) => `${ep.attempt}-${ep.rank}-${ep.t}-${i}`, {
              rowCls: (ep) => (ep.replayed ? "episode-replayed" : undefined),
            })
          ) : (
            <p className="run-panel-empty">No episodes for these filters.</p>
          )}
          <div className="episode-list-footer">
            <p className="episode-note episode-list-count">
              {rows.length
                ? `Showing ${(st.offset + 1).toLocaleString()}–${(st.offset + rows.length).toLocaleString()} of ${list.total.toLocaleString()}`
                : `0 of ${list.total.toLocaleString()}`}
              {st.replayed ? ", including replayed episodes" : ", replayed episodes hidden"}
            </p>
            {list.total > PAGE &&
              U.pager(st.offset, PAGE, list.total, (offset) => patch({ offset }), {
                item: "episodes",
                cls: "pagination-controls",
              })}
          </div>
        </>,
      )}
    </div>
  );
}
