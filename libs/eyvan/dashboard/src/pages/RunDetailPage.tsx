// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  ArrowLeft,
  ChevronsDownUp,
  ChevronsUpDown,
  Columns2,
  Columns3,
  GitCompareArrows,
  Star,
  Workflow,
} from "lucide-react";
import { useCallback, useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { ApiError } from "../api/client";
import { MetricGroupSection, mergeSingleChartGroups, resolveVisibleGroupKeys } from "../components/MetricGroupSection";
import { TeamNotesPanel } from "../components/TeamNotesPanel";
import { MetaItem, RunStatus } from "../components/TrackingMeta";
import * as U from "../components/ui";
import {
  filterMetricGroups,
  formatChartValue,
  groupMetricKeys,
  INITIAL_GROUP_PAGE_SIZE,
  isTerminalRunStatus,
  naturalCompare,
} from "../lib/metricGrouping";
import { useAsyncAction } from "../lib/usePolledResource";
import { navigate, type RunTab } from "../routing";
import type * as T from "../types";
import { RunCompletions, type CompletionLoaders } from "./RunCompletions";
import { RunEpisodes, type EpisodeLoaders } from "./RunEpisodes";
import { RunHistograms, type HistogramLoader } from "./RunHistograms";
import { RunMedia, type MediaLoaders } from "./RunMedia";
import { RunRollouts, type RolloutLoaders } from "./RunRollouts";

interface RunDetailPageProps
  extends Partial<EpisodeLoaders>,
    Partial<RolloutLoaders>,
    Partial<CompletionLoaders>,
    Partial<MediaLoaders>,
    U.NotesProps {
  runId: string;
  tab?: RunTab;
  onTabChange?: (tab: RunTab) => void;
  loadHistograms?: HistogramLoader;
  loadRun: (runId: string, signal: AbortSignal) => Promise<T.RunDetail>;
  loadSeries: (runId: string, options: T.RunSeriesOptions, signal: AbortSignal) => Promise<T.RunSeriesResponse>;
  onBack: () => void;
  onOpenWorkload: (workloadId: string) => void;
  loadExperiments?: (signal: AbortSignal) => Promise<T.ExperimentRecord[]>;
  onUpdateRunSharing?: (runId: string, patch: T.RunSharingPatch) => Promise<T.RunCollaborationOverlay>;
  onCompareWith?: (runIds: string[]) => void;
  onOpenExperiment?: (experimentId: string) => void;
  onOpenWorkflow?: (workflowId: string) => void;
  onNotify?: (message: string) => void;
  refreshRevision?: number;
}

type SeriesCache = { scopeKey: string; seriesByKey: Map<string, T.RunSeries>; fetchedRevByKey: Map<string, number> };
const EMPTY_MAP: ReadonlyMap<string, T.RunSeries> = new Map();
const EMPTY_SET: ReadonlySet<string> = new Set();
const newCache = (scopeKey: string): SeriesCache => ({ scopeKey, seriesByKey: new Map(), fetchedRevByKey: new Map() });
const COLS_OPTS = [
  [2, Columns2],
  [3, Columns3],
] as const;
const SUB_TABS = ["episodes", "histograms", "rollouts", "completions", "media"] as const;
type Attempt = T.RunDetail["attempt_list"][number];
/** The tracker derives the run's status from its latest attempt, so an unfinished latest attempt has that status. */
const attemptCols = (run: T.RunDetail) => {
  const latest = Math.max(...run.attempt_list.map((a) => a.attempt));
  return [
    U.col<Attempt>("a", "Attempt", (a) => a.attempt),
    U.col<Attempt>("first", "First step", (a) => a.first_step ?? U.DASH, "R:numeric"),
    U.col<Attempt>("last", "Last step", (a) => a.last_step ?? U.DASH, "R:numeric"),
    U.col<Attempt>("status", "Status", (a) => (
      <RunStatus status={a.status ?? (a.attempt === latest ? run.status : "unknown")} />
    )),
  ];
};
const DROP_REASONS: Partial<Record<string, string>> = {
  rate: "logged too fast",
  keys: "too many metric names",
  invalid: "invalid values",
  queue: "upload queue full",
};

function DroppedWarning({ dropped }: { dropped: T.RunDetail["stats"]["dropped"] }) {
  const reasons = Object.entries(dropped).flatMap(([key, count]) =>
    count > 0 ? [{ reason: DROP_REASONS[key] ?? key, count }] : [],
  );
  if (!reasons.length) return null;
  const total = reasons.reduce((sum, r) => sum + r.count, 0);
  return (
    <div className="tracking-banner run-dropped-banner" role="note">
      <strong>{U.plural(total, "record")} dropped. Charts may have gaps.</strong>
      {reasons.map((r) => (
        <span key={r.reason}>
          {r.count.toLocaleString()} {r.reason}
        </span>
      ))}
    </div>
  );
}

/** The experiment's own metric, if it names one and this run recorded it. Never guessed from metric names. */
function mainMetric(run: T.RunDetail, experiments: T.ExperimentRecord[]): { key: string; value: number } | null {
  const key = experiments.find((e) => e.id === run.experiment_id)?.metric_key;
  const value = key ? (run.latest_metrics?.[key] ?? run.summary[key]) : undefined;
  return key && typeof value === "number" && Number.isFinite(value) ? { key, value } : null;
}
const runFingerprint = (v: T.RunDetail) =>
  `${v.run_id}|${v.status}|${v.last_step}|${v.stats?.records ?? 0}|${v.attempts}|${v.completion_groups ?? 0}|${v.rollouts ?? 0}|${v.episodes?.train ?? 0}|${v.episodes?.eval ?? 0}|${v.keys.length}|${v.hist_keys?.length ?? 0}|${v.table_keys?.length ?? 0}|${v.media_keys?.length ?? 0}`;
const fact = (label: string, value: ReactNode, o: { mono?: boolean; testId?: string } = {}) => (
  <div key={label} data-testid={o.testId}>
    <dt>{label}</dt>
    <dd className={o.mono ? "monospace" : undefined}>{value}</dd>
  </div>
);
const INIT_UI = {
  search: "",
  sharedInput: "",
  expOv: {} as Record<string, boolean>,
  searchOv: {} as Record<string, boolean>,
  subgroups: {} as Record<string, string>,
  limits: {} as Record<string, number>,
  isTerminal: false,
  loadedAt: 0,
  changingExperiment: false,
};
const clockTime = (ms: number) =>
  new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });

const profileCategories = new Set(["compute", "communication", "input", "compilation", "memory", "idle"]);
const isStep = (value: unknown): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 0;

function attemptProfiles(run: T.RunDetail) {
  const attempts = run.attempt_list;
  if (new Set(attempts.map((row) => row.attempt)).size !== attempts.length) return [];
  return attempts.flatMap(({ attempt, first_step, last_step }) => {
    const raw = run.summary[`profile_v1_${attempt}`];
    if (
      !raw ||
      typeof raw !== "object" ||
      !("run_id" in raw) ||
      raw.run_id !== run.run_id ||
      !("attempt" in raw) ||
      !isStep(attempt) ||
      raw.attempt !== attempt ||
      !("first_step" in raw && "last_step" in raw && "total_ms" in raw) ||
      !isStep(first_step) ||
      !isStep(last_step) ||
      !isStep(raw.first_step) ||
      !isStep(raw.last_step) ||
      raw.first_step < first_step ||
      raw.first_step > raw.last_step ||
      raw.last_step > last_step ||
      !raw.total_ms ||
      typeof raw.total_ms !== "object"
    )
      return [];
    const values = Object.entries(raw.total_ms);
    if (
      !values.length ||
      values.some(
        ([key, ms]) => !profileCategories.has(key) || !Number.isFinite(ms) || ms < 0 || ms > Number.MAX_SAFE_INTEGER,
      )
    )
      return [];
    return [{ attempt, first: raw.first_step, last: raw.last_step, values: Object.fromEntries(values) }];
  });
}

function JsonPanel({ title, subtitle, values }: { title: string; subtitle?: string; values: Record<string, unknown> }) {
  const [filter, setFilter] = useState("");
  const entries = useMemo(() => Object.entries(values).sort(([a], [b]) => naturalCompare(a, b)), [values]);
  const q = filter.trim().toLowerCase(),
    lo = title.toLowerCase();
  const visible = useMemo(
    () =>
      q ? entries.filter(([k, v]) => k.toLowerCase().includes(q) || U.fmtJson(v).toLowerCase().includes(q)) : entries,
    [entries, q],
  );
  return (
    <U.Panel
      title={title}
      subtitle={subtitle}
      className="run-json-panel"
      actions={
        <span className="panel-header-count">
          {q ? `${visible.length} / ${entries.length}` : entries.length} {entries.length === 1 ? "entry" : "entries"}
        </span>
      }
    >
      {entries.length > 10 && (
        <div className="run-kv-filter">{U.searchBox(filter, setFilter, `Filter ${lo}`, `Filter ${lo}…`)}</div>
      )}
      {visible.length ? (
        U.kvGrid(
          "run-kv run-kv-scroll",
          visible.map(([k, v]) => [k, U.fmtJson(v)]),
        )
      ) : (
        <p className="run-panel-empty">{entries.length ? `No matching ${lo} keys.` : "Nothing logged yet."}</p>
      )}
    </U.Panel>
  );
}

const joinNames = (names: string[]) =>
  names.length < 2 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;

/** Read-only "Shared" visibility: names joined in prose; 4+ names collapse behind a disclosure (no hover-only text). */
function SharedWithText({ names }: { names: string[] }) {
  if (!names.length) return <>Shared, but with no one yet</>;
  if (names.length <= 3) return <>Shared with {joinNames(names)}</>;
  return (
    <details className="collab-shared-all">
      <summary>
        Shared with {names.slice(0, 2).join(", ")} and {names.length - 2} others
      </summary>
      {joinNames(names)}
    </details>
  );
}

export function RunDetailPage(p: RunDetailPageProps) {
  const { runId, loadRun, loadSeries, tab = "charts", refreshRevision = 0 } = p;
  const tabId = useId(),
    sharing = useAsyncAction(),
    sharedDirty = useRef(false),
    lastFp = useRef<string | null>(null);
  const [ui, patchUi, setUi] = U.usePatch(INIT_UI);
  const [seriesErr, setSeriesErr] = useState<{ scopeKey: string; error: Error } | null>(null);
  const [rev, setRev] = useState({ manual: 0, data: 0 });
  const [ctrl, patchCtrl] = U.usePatch({ x: "step", smoothing: 0, density: 2 as 2 | 3 });

  const runRes = U.useQuery(
    async (s) => {
      const val = await loadRun(runId, s);
      if (!s.aborted) {
        const fp = runFingerprint(val);
        if (lastFp.current !== null && lastFp.current !== fp) setRev((r) => ({ ...r, data: r.data + 1 }));
        lastFp.current = fp;
        patchUi({
          isTerminal: isTerminalRunStatus(val.status),
          loadedAt: Date.now(),
          ...(sharedDirty.current ? {} : { sharedInput: (val.shared_with ?? []).join(", ") }),
        });
      }
      return val;
    },
    [runId, loadRun],
    { rev: refreshRevision, pollMs: ui.isTerminal ? 0 : 10_000, keep: true },
  );
  const expRes = U.useQuery((s) => p.loadExperiments!(s), [p.loadExperiments], {
    enabled: Boolean(p.loadExperiments),
    rev: refreshRevision,
  });
  const experiments = expRes.data ?? [];
  const activeRun = runRes.data?.run_id === runId ? runRes.data : null;

  useEffect(() => {
    lastFp.current = null;
    sharedDirty.current = false;
    setUi(INIT_UI);
    sharing.clearError();
    runRes.setError(null);
  }, [runId]);
  useEffect(() => {
    setUi((prev) => (Object.keys(prev.searchOv).length ? { ...prev, searchOv: {} } : prev));
  }, [ui.search, setUi]);

  const allGroups = useMemo(() => (activeRun ? groupMetricKeys(activeRun.keys) : []), [activeRun]);
  const filteredGroups = useMemo(
    () => mergeSingleChartGroups(filterMetricGroups(allGroups, ui.search), allGroups),
    [allGroups, ui.search],
  );
  const searchActive = ui.search.trim().length > 0;
  const isExpanded = useCallback(
    (id: string, def: boolean) =>
      searchActive ? (id in ui.searchOv ? ui.searchOv[id] : true) : id in ui.expOv ? ui.expOv[id] : def,
    [searchActive, ui.searchOv, ui.expOv],
  );
  const limitFor = useCallback(
    (id: string, len: number) =>
      id in ui.limits ? ui.limits[id] : searchActive && len <= 36 ? len : INITIAL_GROUP_PAGE_SIZE,
    [ui.limits, searchActive],
  );

  const visibleChartKeys = useMemo(() => {
    if (!activeRun || tab !== "charts") return [] as string[];
    const keys: string[] = [];
    for (const g of filteredGroups) {
      if (!isExpanded(g.id, g.defaultExpanded)) continue;
      const subId = ui.subgroups[g.id] ?? "all",
        sub = subId !== "all" ? g.subgroups.find((i) => i.id === subId) : undefined;
      keys.push(...resolveVisibleGroupKeys(g, subId, limitFor(g.id, (sub ?? g).keys.length)).visibleKeys);
    }
    return keys;
  }, [activeRun, tab, filteredGroups, isExpanded, ui.subgroups, limitFor]);

  const scopeKey = `${runId}\0${ctrl.x}`,
    effectiveRev = rev.data + rev.manual + refreshRevision,
    visibleSig = visibleChartKeys.join("\n");
  const [cache, setCache] = useState<SeriesCache>(() => newCache(scopeKey));
  const cacheRef = useRef(cache);
  if (cacheRef.current.scopeKey !== scopeKey) cacheRef.current = newCache(scopeKey);
  const [loadingState, setLoadingState] = useState<{ scopeKey: string; keys: Set<string> }>({
    scopeKey,
    keys: new Set(),
  });

  useEffect(() => {
    const ac = new AbortController(),
      visibleKeys = visibleSig ? visibleSig.split("\n") : [];
    const cur = cacheRef.current.scopeKey === scopeKey ? cacheRef.current : newCache(scopeKey);
    cacheRef.current = cur;
    const missing = tab === "charts" ? visibleKeys.filter((k) => cur.fetchedRevByKey.get(k) !== effectiveRev) : [];
    if (!missing.length) {
      setLoadingState((prev) => (prev.keys.size ? { scopeKey, keys: new Set() } : prev));
      return () => ac.abort();
    }
    setLoadingState({ scopeKey, keys: new Set(missing) });
    Promise.all(
      Array.from({ length: Math.ceil(missing.length / 32) }, (_, i) =>
        loadSeries(runId, { keys: missing.slice(i * 32, (i + 1) * 32), x: ctrl.x, points: 1000 }, ac.signal),
      ),
    )
      .then((responses) => {
        if (ac.signal.aborted) return;
        const base = cacheRef.current.scopeKey === scopeKey ? cacheRef.current : newCache(scopeKey);
        const nextSeries = new Map(base.seriesByKey),
          nextFetched = new Map(base.fetchedRevByKey);
        for (const k of missing) nextFetched.set(k, effectiveRev);
        for (const r of responses) for (const item of r.series) nextSeries.set(item.key, item);
        cacheRef.current = { scopeKey, seriesByKey: nextSeries, fetchedRevByKey: nextFetched };
        setCache(cacheRef.current);
        setLoadingState({ scopeKey, keys: new Set() });
        setSeriesErr(null);
      })
      .catch((r: unknown) => {
        if (ac.signal.aborted) return;
        setLoadingState({ scopeKey, keys: new Set() });
        setSeriesErr({ scopeKey, error: r instanceof Error ? r : new Error("Unable to load metric series") });
      });
    return () => ac.abort();
  }, [runId, ctrl.x, tab, scopeKey, effectiveRev, visibleSig, loadSeries]);

  const retry = () => {
    setSeriesErr(null);
    setRev((r) => ({ ...r, manual: r.manual + 1 }));
    runRes.reload();
  };
  if (runRes.error && !activeRun) return <U.TrackingState error={runRes.error} onRetry={retry} />;
  if (!activeRun) return <U.LoadingState label="Loading run" />;

  const activeSeries = cache.scopeKey === scopeKey ? cache.seriesByKey : EMPTY_MAP,
    activeFetched = cache.scopeKey === scopeKey ? new Set(cache.fetchedRevByKey.keys()) : EMPTY_SET,
    activeLoading = loadingState.scopeKey === scopeKey ? loadingState.keys : EMPTY_SET,
    activeSeriesErr = seriesErr?.scopeKey === scopeKey ? seriesErr.error : null;

  const tabs: RunTab[] = [
    "charts",
    "config",
    "episodes",
    ...(activeRun.hist_keys?.length || tab === "histograms" ? (["histograms"] as const) : []),
    ...(activeRun.rollouts || tab === "rollouts" ? (["rollouts"] as const) : []),
    ...(activeRun.completion_groups || tab === "completions" ? (["completions"] as const) : []),
    ...(activeRun.table_keys?.length || activeRun.media_keys?.length || tab === "media" ? (["media"] as const) : []),
  ];
  const changeTab = (next: RunTab) => {
    if (p.onTabChange) p.onTabChange(next);
    else navigate({ section: "runs", runId, tab: next });
  };
  const canManage = Boolean(
    p.onUpdateRunSharing &&
      (p.canAdminister || !activeRun.owner || !p.currentSubject || activeRun.owner === p.currentSubject),
  );
  const patchRun = (
    patch: T.RunSharingPatch,
    msg: (u: T.RunCollaborationOverlay) => string,
    err: string,
    after?: (u: T.RunCollaborationOverlay) => Partial<T.RunDetail> | void,
  ) =>
    void sharing.run(async () => {
      const u = await p.onUpdateRunSharing!(activeRun.run_id, patch),
        extra = after?.(u) ?? {};
      runRes.setData((prev) =>
        prev
          ? {
              ...prev,
              visibility: u.visibility,
              shared_with: u.shared_with,
              pinned: u.pinned,
              experiment_id: u.experiment_id,
              ...extra,
            }
          : prev,
      );
      p.onNotify?.(msg(u));
    }, err);

  const { profile_summary, ...other } = activeRun.summary;
  const summary = Object.fromEntries(Object.entries(other).filter(([key]) => !key.startsWith("profile_v1_")));
  // Only surface scalar evidence from the tracker, never trace payloads or artifact locations.
  const profile =
    profile_summary && typeof profile_summary === "object" && !Array.isArray(profile_summary)
      ? Object.fromEntries(Object.entries(profile_summary).filter(([, value]) => Number.isFinite(value)))
      : {};
  const totalKeys = activeRun.keys.length,
    matchedKeys = filteredGroups.reduce((s, g) => s + g.keys.length, 0);
  const setExpKey = (ov: Record<string, boolean>) =>
    patchUi((prev) => (searchActive ? { searchOv: { ...prev.searchOv, ...ov } } : { expOv: { ...prev.expOv, ...ov } }));
  const hardSeriesErr =
    activeSeriesErr &&
    (activeSeries.size === 0 || (activeSeriesErr instanceof ApiError && activeSeriesErr.status === 503));
  const metric = mainMetric(activeRun, experiments),
    canLinkExperiment = canManage && experiments.length > 0;
  const tabCounts: Partial<Record<RunTab, number>> = {
    charts: activeRun.keys_count,
    episodes: (activeRun.episodes?.train ?? 0) + (activeRun.episodes?.eval ?? 0),
    histograms: activeRun.hist_keys?.length ?? 0,
    rollouts: activeRun.rollouts ?? 0,
    completions: activeRun.completion_groups ?? 0,
    media: (activeRun.table_keys?.length ?? 0) + (activeRun.media_keys?.length ?? 0),
  };

  const wfId = activeRun.tags.find((t) => t.startsWith("workflow:"))?.slice(9) ?? "",
    wfVer = activeRun.tags.find((t) => t.startsWith("workflow_v:"))?.slice(11);
  const wfChip = (
    <>
      <Workflow size={11} aria-hidden="true" />
      {wfId}
      {wfVer ? ` (v${wfVer})` : ""}
    </>
  );
  const common = { run: activeRun, revision: effectiveRev, onRetry: retry };
  const renderSub = (id: (typeof SUB_TABS)[number]) => {
    if (id === "episodes" && p.loadEpisodes && p.loadEpisodeCurve && p.loadEpisodeBreakdown)
      return (
        <RunEpisodes
          {...common}
          loadEpisodes={p.loadEpisodes}
          loadEpisodeCurve={p.loadEpisodeCurve}
          loadEpisodeBreakdown={p.loadEpisodeBreakdown}
          loadHistograms={p.loadHistograms}
        />
      );
    if (id === "histograms" && p.loadHistograms) return <RunHistograms {...common} loadHistograms={p.loadHistograms} />;
    if (id === "rollouts" && p.loadRollouts && p.loadRollout && p.loadBlob)
      return (
        <RunRollouts
          key={activeRun.run_id}
          {...common}
          loadRollouts={p.loadRollouts}
          loadRollout={p.loadRollout}
          loadBlob={p.loadBlob}
        />
      );
    if (id === "completions" && p.loadCompletions && p.loadCompletion && p.loadCompletionStats)
      return (
        <RunCompletions
          key={activeRun.run_id}
          {...common}
          loadCompletions={p.loadCompletions}
          loadCompletion={p.loadCompletion}
          loadCompletionStats={p.loadCompletionStats}
        />
      );
    if (id === "media" && p.loadTable && p.loadMedia && p.loadBlob)
      return (
        <RunMedia
          key={activeRun.run_id}
          {...common}
          loadTable={p.loadTable}
          loadMedia={p.loadMedia}
          loadBlob={p.loadBlob}
        />
      );
    const emptyMsg: Record<(typeof SUB_TABS)[number], [string, string]> = {
      episodes: ["No episodes yet", "Log train and eval outcomes with run.episode()."],
      histograms: ["No histograms yet", "Log distributions with run.histogram()."],
      rollouts: ["No rollouts yet", "Log sampled trajectories with run.rollout()."],
      completions: ["No completion groups yet", "Log prompt groups with run.completions()."],
      media: ["No media yet", "Log tables and media with run.table() and run.media()."],
    };
    return U.empty(...emptyMsg[id]);
  };
  const onTabKey = (idx: number, key: string, prevent: () => void) => {
    const n: number | undefined = {
      ArrowRight: (idx + 1) % tabs.length,
      ArrowLeft: (idx + tabs.length - 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    }[key];
    if (n === undefined) return;
    prevent();
    document.getElementById(`${tabId}-${tabs[n]}-tab`)?.focus();
    changeTab(tabs[n]);
  };
  return (
    <div className="page-stack">
      <div className="tracking-meta">
        {U.tb("All runs", p.onBack, "tracking-back", { icon: ArrowLeft })}
        <MetaItem label="Run ID" mono>
          {activeRun.run_id}
        </MetaItem>
        <U.CopyBtn
          text={activeRun.run_id}
          label="Copy ID"
          aria="Copy run ID"
          title="Copy run ID"
          cls="tracking-meta-action"
        />
        <MetaItem label="Project" mono>
          {activeRun.org_id}/{activeRun.project_id}
        </MetaItem>
        {!runRes.error && (
          <span className={`tracking-live-state${ui.isTerminal ? "" : " tracking-live-active"}`}>
            {ui.isTerminal ? `Not refreshing: run is ${activeRun.status}` : "Live, refreshes every 10s"}
          </span>
        )}
        {U.refreshBtn("Refresh run", retry, "Refresh run data now")}
      </div>
      {runRes.error &&
        U.refreshWarn(`Showing data from ${clockTime(ui.loadedAt)}. ${runRes.error.message}`, runRes.error, retry, {
          title: "Couldn't refresh",
        })}

      <section className="run-heading">
        <div className="run-heading-main">
          <h2>
            <span className="run-heading-title">{activeRun.name}</span>
            <RunStatus status={activeRun.status} />
          </h2>
          {U.tagList(activeRun.tags)}
        </div>
        <dl className="run-facts">
          {metric && (
            <div className="run-main-metric" data-testid="run-main-metric">
              <dt title="Latest value of the metric this run's experiment is ranked by">{metric.key}</dt>
              <dd>{formatChartValue(metric.value, true)}</dd>
            </div>
          )}
          {fact("Researcher", activeRun.owner || "Unassigned")}
          {fact("Duration", U.fmtDur(activeRun.duration_s))}
          {fact("Last step", activeRun.last_step?.toLocaleString() ?? "None yet")}
          {fact("Attempts", activeRun.attempts)}
          {activeRun.group && fact("Group", activeRun.group)}
          {(activeRun.experiment || canLinkExperiment) &&
            fact(
              "Experiment",
              <span className="run-experiment">
                {canLinkExperiment && ui.changingExperiment
                  ? U.srSel(
                      "Linked experiment",
                      activeRun.experiment_id ?? "",
                      (v) =>
                        patchRun(
                          { experiment_id: v || null },
                          (u) => {
                            const e = experiments.find((i) => i.id === u.experiment_id);
                            return e ? `Linked to ${e.name}` : "Unlinked from experiment";
                          },
                          "Unable to link experiment",
                          (u) => ({ experiment: experiments.find((i) => i.id === u.experiment_id)?.name ?? null }),
                        ),
                      [["", "None"], ...experiments.map((e) => [e.id, e.name] as const)],
                      { cls: "collab-compact-select", disabled: sharing.busy },
                    )
                  : activeRun.experiment_id && activeRun.experiment && p.onOpenExperiment
                    ? U.tb(activeRun.experiment, () => p.onOpenExperiment!(activeRun.experiment_id!), "run-fact-link")
                    : (activeRun.experiment ?? "None")}
                {canLinkExperiment &&
                  U.tb(
                    ui.changingExperiment ? "Done" : "Change",
                    () => patchUi({ changingExperiment: !ui.changingExperiment }),
                    "run-experiment-change",
                    {
                      expanded: ui.changingExperiment,
                      aria: ui.changingExperiment ? "Done changing experiment" : "Change experiment",
                    },
                  )}
              </span>,
            )}
          {activeRun.workload_id &&
            !runRes.error &&
            fact(
              "Workload",
              <>
                {U.tb(activeRun.workload_id, () => p.onOpenWorkload(activeRun.workload_id!), "run-fact-link monospace")}
                <small className="run-fact-note">
                  Device metrics show the current workload attempt, which may differ from this run.
                </small>
              </>,
            )}
          {wfId &&
            fact(
              "Workflow",
              p.onOpenWorkflow ? (
                U.rb(wfChip, () => p.onOpenWorkflow!(wfId), "wf-origin-chip")
              ) : (
                <span className="wf-origin-chip">{wfChip}</span>
              ),
              { testId: "run-workflow-origin" },
            )}
        </dl>
      </section>

      {(p.onUpdateRunSharing || p.onCompareWith || activeRun.visibility) &&
        U.region(
          { aria: "Run collaboration and sharing", cls: "collab-sharing-bar" },
          <>
            <div className="collab-sharing-items">
              <div className="collab-sharing-item">
                <span className="collab-sharing-label">Visibility</span>
                {canManage ? (
                  U.srSel(
                    "Run visibility",
                    activeRun.visibility ?? "team",
                    (v) =>
                      patchRun(
                        { visibility: v as T.RunVisibility },
                        (u) => `Visibility set to ${u.visibility}`,
                        "Unable to update visibility",
                        (u) => {
                          if (u.visibility !== "shared") sharedDirty.current = false;
                          if (!sharedDirty.current) patchUi({ sharedInput: (u.shared_with ?? []).join(", ") });
                        },
                      ),
                    U.VIS_OPTS,
                    { cls: "collab-compact-select", disabled: sharing.busy },
                  )
                ) : (
                  <span className="collab-sharing-value">
                    {activeRun.visibility === "private" ? (
                      "Private, visible to the owner and project admins"
                    ) : activeRun.visibility === "shared" ? (
                      <SharedWithText names={activeRun.shared_with ?? []} />
                    ) : (
                      "Team, visible to everyone in the project"
                    )}
                  </span>
                )}
              </div>
              {activeRun.visibility === "shared" &&
                canManage &&
                U.sharedWithForm(
                  "Shared with users",
                  ui.sharedInput,
                  (sharedInput) => {
                    sharedDirty.current = true;
                    patchUi({ sharedInput });
                  },
                  () =>
                    patchRun(
                      { visibility: "shared", shared_with: U.csv(ui.sharedInput) },
                      () => "Shared collaborators updated",
                      "Unable to update shared collaborators",
                      (u) => {
                        sharedDirty.current = false;
                        patchUi({ sharedInput: u.shared_with.join(", ") });
                      },
                    ),
                  sharing.busy,
                )}
            </div>
            <div className="collab-sharing-actions">
              {canManage &&
                U.btn(
                  <>
                    <Star size={12} fill={activeRun.pinned ? "currentColor" : "none"} aria-hidden="true" />
                    {activeRun.pinned ? "Pinned baseline" : "Pin baseline"}
                  </>,
                  () =>
                    patchRun(
                      { pinned: !activeRun.pinned },
                      (u) => (u.pinned ? "Pinned as baseline" : "Unpinned baseline"),
                      "Unable to update pin state",
                    ),
                  {
                    dis: sharing.busy,
                    cls: activeRun.pinned ? "collab-pin-active" : undefined,
                    pressed: Boolean(activeRun.pinned),
                  },
                )}
              {p.onCompareWith &&
                U.btn("Compare with…", () => p.onCompareWith!([activeRun.run_id]), {
                  icon: GitCompareArrows,
                  size: 13,
                })}
            </div>
            <U.FormError error={sharing.error} />
          </>,
        )}

      <div className="tabs run-tabs" role="tablist" aria-label="Run views">
        {tabs.map((val, idx) => {
          const c = tabCounts[val],
            lbl = val[0].toUpperCase() + val.slice(1);
          return (
            <button
              key={val}
              type="button"
              role="tab"
              id={`${tabId}-${val}-tab`}
              aria-controls={`${tabId}-${val}-panel`}
              aria-selected={tab === val}
              tabIndex={tab === val ? 0 : -1}
              className={tab === val ? "tab-active" : undefined}
              title={c && c > 0 ? `${lbl} (${c.toLocaleString()})` : lbl}
              onClick={() => changeTab(val)}
              onKeyDown={(e) => onTabKey(idx, e.key, () => e.preventDefault())}
            >
              {lbl}
              {c !== undefined && c > 0 && (
                <span className="run-tab-count" aria-hidden="true">
                  {c.toLocaleString()}
                </span>
              )}
            </button>
          );
        })}
      </div>

      <div
        role="tabpanel"
        id={`${tabId}-charts-panel`}
        aria-labelledby={`${tabId}-charts-tab`}
        hidden={tab !== "charts"}
        className="run-tab-panel"
      >
        {tab === "charts" && (
          <>
            <DroppedWarning dropped={activeRun.stats.dropped} />
            {activeRun.errors.length > 0 && (
              <section className="panel run-index-errors" role="alert">
                <h2>Some data could not be read</h2>
                <p>These segments are missing from the charts. Other metrics remain available.</p>
                {activeRun.errors.map((e) => (
                  <p key={e.segment} className="run-index-error">
                    <code>{e.segment}</code>
                    <span>{e.error}</span>
                  </p>
                ))}
              </section>
            )}
            <div className="tracking-toolbar charts-toolbar">
              {totalKeys > 0 && (
                <div className="charts-search-wrap">
                  {U.clearSearch(
                    ui.search,
                    (search) => patchUi({ search }),
                    "Filter metrics",
                    "Clear metric filter",
                    "Filter groups or keys…",
                    "search-field charts-search-field",
                  )}
                  <span className="charts-match-count" data-testid="metric-match-count">
                    {searchActive
                      ? `${matchedKeys.toLocaleString()} / ${totalKeys.toLocaleString()} keys`
                      : `${U.plural(totalKeys, "key")} in ${U.plural(filteredGroups.length, "group")}`}
                  </span>
                </div>
              )}
              <div className="charts-toolbar-controls">
                {U.sel(
                  "X axis",
                  ctrl.x,
                  (x) => {
                    patchCtrl({ x });
                    setSeriesErr(null);
                  },
                  [...new Set(["step", "time", ...activeRun.axes])],
                )}
                {U.emaRange(ctrl.smoothing, (smoothing) => patchCtrl({ smoothing }))}
                {totalKeys > 0 && (
                  <>
                    <div className="charts-group-actions">
                      {U.btn(
                        "Expand all",
                        () => setExpKey(Object.fromEntries(filteredGroups.map((g) => [g.id, true]))),
                        { icon: ChevronsUpDown, title: "Expand all metric sections" },
                      )}
                      {U.btn(
                        "Collapse all",
                        () => setExpKey(Object.fromEntries(filteredGroups.map((g) => [g.id, false]))),
                        { icon: ChevronsDownUp, title: "Collapse all metric sections" },
                      )}
                    </div>
                    <div className="segmented" role="group" aria-label="Grid columns">
                      {COLS_OPTS.map(([c, Icon]) =>
                        U.rb(null, () => patchCtrl({ density: c }), ctrl.density === c ? "segment-active" : undefined, {
                          key: c,
                          pressed: ctrl.density === c,
                          tip: `${c} columns`,
                          icon: Icon,
                        }),
                      )}
                    </div>
                  </>
                )}
              </div>
            </div>

            {activeSeriesErr &&
              !hardSeriesErr &&
              U.refreshWarn(`Live series refresh failed: ${activeSeriesErr.message}`, activeSeriesErr, retry, {
                title: "Live series refresh failed",
              })}

            {hardSeriesErr ? (
              <U.TrackingState error={activeSeriesErr!} onRetry={retry} />
            ) : totalKeys ? (
              filteredGroups.length ? (
                <div className="metric-groups-stack">
                  {filteredGroups.map((group) => {
                    const expanded = isExpanded(group.id, group.defaultExpanded);
                    return (
                      <MetricGroupSection
                        key={group.id}
                        group={group}
                        expanded={expanded}
                        onToggle={() => setExpKey({ [group.id]: !expanded })}
                        activeSubgroup={ui.subgroups[group.id] ?? "all"}
                        onSelectSubgroup={(s) =>
                          patchUi((prev) => {
                            const limits = { ...prev.limits };
                            delete limits[group.id];
                            return { subgroups: { ...prev.subgroups, [group.id]: s }, limits };
                          })
                        }
                        visibleLimit={limitFor(group.id, group.keys.length)}
                        onShowMore={(n) => patchUi((prev) => ({ limits: { ...prev.limits, [group.id]: n } }))}
                        seriesByKey={activeSeries}
                        fetchedKeys={activeFetched}
                        loadingKeys={activeLoading}
                        x={ctrl.x}
                        smoothing={ctrl.smoothing}
                        density={ctrl.density}
                      />
                    );
                  })}
                </div>
              ) : (
                U.empty(
                  "No matching metrics",
                  `No metric keys matched "${ui.search.trim()}". Clear the filter to inspect all ${totalKeys.toLocaleString()} keys.`,
                )
              )
            ) : (
              U.empty("No metrics yet", "Log scalars with run.log() to populate the chart grid.")
            )}

            {!runRes.error && Object.keys(profile).length > 0 && <JsonPanel title="Profile summary" values={profile} />}
            {!runRes.error &&
              attemptProfiles(activeRun).map(({ attempt, first, last, values }) => (
                <JsonPanel
                  key={attempt}
                  title={`Attempt ${attempt} profile`}
                  subtitle={`Steps ${first} to ${last}. Total time in ms, as reported by the run.`}
                  values={values}
                />
              ))}
            <JsonPanel title="Summary" values={summary} />
            {U.region(
              { aria: "Logging statistics", title: "Logging statistics" },
              U.kvGrid("run-stats", [
                ["Records", activeRun.stats.records.toLocaleString()],
                ["Spilled", activeRun.stats.spilled.toLocaleString()],
                ...Object.entries(activeRun.stats.dropped).map(([k, n]): [string, string, string?] => [
                  `Dropped (${k})`,
                  n.toLocaleString(),
                  n ? "run-dropped" : undefined,
                ]),
              ]),
            )}
            <U.Panel title="Attempt history" className="data-panel">
              {U.tbl(activeRun.attempt_list, attemptCols(activeRun), (a) => String(a.attempt))}
            </U.Panel>
            {p.loadNotes && (
              <TeamNotesPanel
                targetType="run"
                targetId={activeRun.run_id}
                loadNotes={p.loadNotes}
                onCreateNote={p.onCreateNote}
                onDeleteNote={p.onDeleteNote}
                currentSubject={p.currentSubject}
                canAdminister={p.canAdminister ?? false}
                availableMetrics={activeRun.keys}
                collapsible
                defaultOpen={(activeRun.notes_count ?? 0) > 0}
                refreshRevision={effectiveRev}
              />
            )}
          </>
        )}
      </div>

      <div
        role="tabpanel"
        id={`${tabId}-config-panel`}
        aria-labelledby={`${tabId}-config-tab`}
        hidden={tab !== "config"}
        className="run-tab-panel run-config"
      >
        {tab === "config" && <JsonPanel title="Config" values={activeRun.config} />}
      </div>

      {SUB_TABS.map((id) => (
        <div
          key={id}
          role="tabpanel"
          id={`${tabId}-${id}-panel`}
          aria-labelledby={`${tabId}-${id}-tab`}
          hidden={tab !== id}
          className="run-tab-panel"
        >
          {tab === id && renderSub(id)}
        </div>
      ))}
    </div>
  );
}
