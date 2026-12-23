// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { GitCompareArrows, Star } from "lucide-react";
import { useMemo, useState } from "react";

import { ApiError } from "../api/client";
import { RUN_STATUS_GROUPS, RunStatus, runStatusGroup, runStatusLabel, VisIcon } from "../components/TrackingMeta";
import * as U from "../components/ui";
import { formatDateTime, formatRelativeTime } from "../lib/format";
import { formatChartValue } from "../lib/metricGrouping";
import { navigate } from "../routing";
import type * as T from "../types";

interface RunsPageProps {
  /** Loads the most recent runs, up to the server's default of 200. */
  loadRuns: (signal: AbortSignal) => Promise<T.RunSummary[]>;
  /** Loads the most recent `limit` runs. Without it the list stops at 200 and offers no "Load older". */
  loadRunsUpTo?: (limit: number, signal: AbortSignal) => Promise<T.RunSummary[]>;
  /** Project shown in the "log a first run" snippet. */
  projectId?: string;
  onOpenRun: (runId: string) => void;
  onCompareRuns?: (runIds: string[]) => void;
  onOpenExperiment?: (experimentId: string) => void;
  currentSubject?: string | null;
  refreshRevision?: number;
}

/** Default page size of GET /tracking/runs, and the most it accepts. */
const RUNS_PAGE = 200;
const RUNS_MAX = 1000;
const PRIO_TOKENS =
  "val/loss eval/loss train/loss loss/policy loss reward/mean mean_reward reward pass_rate accuracy eval return tokens_per_sec sps".split(
    " ",
  );
const NOISY_PFX = ["grad_norm/parameters/", "parameters/", "weights/", "activations/"];

const fin = (v: number | null | undefined, fb: number) => (typeof v === "number" && Number.isFinite(v) ? v : fb);
const updatedIso = (t: number) => {
  if (!Number.isFinite(t) || t <= 0) return null;
  const d = new Date(t * 1000);
  return Number.isNaN(d.getTime()) ? null : d.toISOString();
};
function numericMetrics(run: T.RunSummary): Record<string, number> {
  const out: Record<string, number> = {};
  for (const src of [run.latest_metrics, run.summary])
    if (src)
      for (const [k, v] of Object.entries(src))
        if (!(k in out) && typeof v === "number" && Number.isFinite(v)) out[k] = v;
  return out;
}
const noiseTier = (k: string) => {
  const lo = k.toLowerCase();
  return NOISY_PFX.some((p) => lo.startsWith(p)) ? 2 : lo.startsWith("grad_norm/") ? 1 : 0;
};
const keyPrio = (k: string) => {
  const n = noiseTier(k);
  if (n) return PRIO_TOKENS.length + n * 100;
  const i = PRIO_TOKENS.findIndex((t) => k.toLowerCase().includes(t));
  return i >= 0 ? i : PRIO_TOKENS.length + 1;
};
function pickTopMetrics(runs: T.RunSummary[], byRun: Map<string, Record<string, number>>): string[] {
  const counts = new Map<string, number>();
  for (const r of runs) for (const k of Object.keys(byRun.get(r.run_id) ?? {})) counts.set(k, (counts.get(k) ?? 0) + 1);
  return [...counts.entries()]
    .sort(([a, ca], [b, cb]) => {
      const dn = noiseTier(a) - noiseTier(b);
      if (dn) return dn;
      const pa = keyPrio(a),
        pb = keyPrio(b),
        ha = pa < PRIO_TOKENS.length,
        hb = pb < PRIO_TOKENS.length;
      return ha !== hb ? (ha ? -1 : 1) : cb - ca || pa - pb || a.localeCompare(b);
    })
    .slice(0, 2)
    .map(([k]) => k);
}

function FirstRunGuide({ projectId }: { projectId?: string }) {
  const snippet = [
    "import eyvan.track",
    "",
    `run = eyvan.track.start("my-first-run", project=${JSON.stringify(projectId ?? "my-project")})`,
    "for step in range(100):",
    '    run.log({"train/loss": 1 / (step + 1)}, step=step)',
    "run.finish()",
  ].join("\n");
  return (
    <U.Panel
      title="No runs yet"
      className="runs-first"
      actions={<U.CopyBtn text={snippet} label="Copy snippet" aria="Copy Python snippet" btn />}
    >
      <p>
        Log your first run by running this where the eyvan Python package is installed.
        {!projectId && " Replace my-project with the ID of this project."}
      </p>
      <pre className="runs-first-code">
        <code>{snippet}</code>
      </pre>
      <p>
        The run appears here on its own. If it does not, set <code>EYVAN_TRACKING_URI</code> to the tracking store this
        server reads, ending in your organization and project IDs, then run it again.
      </p>
    </U.Panel>
  );
}

export function RunsPage(p: RunsPageProps) {
  const { loadRuns, loadRunsUpTo, onOpenRun, onCompareRuns, onOpenExperiment, currentSubject, refreshRevision = 0 } = p;
  const [f, patchF] = U.usePatch({ q: "", status: "all", researcher: "all", visibility: "all", group: "all" });
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const sort = U.useTableSort<string>("updated", "desc");

  const [limit, setLimit] = useState(RUNS_PAGE);
  const runsRes = U.useQuery(
    async (s) => ({ limit, runs: await (loadRunsUpTo ? loadRunsUpTo(limit, s) : loadRuns(s)) }),
    [loadRuns, loadRunsUpTo, limit],
    { rev: refreshRevision, pollMs: 10_000 },
  );
  const runs = runsRes.data?.runs;

  const meta = useMemo(() => {
    const sorted = runs ? [...runs].sort((a, b) => fin(b.updated_at, 0) - fin(a.updated_at, 0)) : [];
    const byRun = new Map<string, Record<string, number>>(),
      otherStatuses = new Set<string>(),
      owners = new Set<string>(),
      groups = new Set<string>();
    let unassigned = false,
      hasOwner = false,
      running = 0;
    for (const r of sorted) {
      byRun.set(r.run_id, numericMetrics(r));
      const group = runStatusGroup(r.status);
      if (!RUN_STATUS_GROUPS.some(([id]) => id === group)) otherStatuses.add(group);
      if (r.owner) {
        owners.add(r.owner);
        hasOwner = true;
      } else unassigned = true;
      if (r.experiment) groups.add(r.experiment);
      if (r.group) groups.add(r.group);
      if (r.status === "running") running += 1;
    }
    const ownerOpts = [...owners].sort((a, b) => a.localeCompare(b));
    if (unassigned && !owners.has("unassigned")) ownerOpts.push("unassigned");
    return {
      sorted,
      byRun,
      statusOpts: [
        ...RUN_STATUS_GROUPS.map(([id, label]) => [id, label] as const),
        ...[...otherStatuses].map((s) => [s, runStatusLabel(s)] as const),
      ],
      ownerOpts,
      groupOpts: [...groups].sort((a, b) => a.localeCompare(b)),
      hasOwner,
      running,
    };
  }, [runs]);

  const query = f.q.trim().toLowerCase();
  const visible = useMemo(() => {
    const list = meta.sorted.filter(
      (r) =>
        (f.status === "all" || runStatusGroup(r.status) === f.status) &&
        (f.researcher === "all" || (r.owner || "unassigned") === f.researcher) &&
        (f.visibility === "mine"
          ? Boolean(currentSubject && r.owner === currentSubject)
          : f.visibility === "all" || (r.visibility ?? "team") === f.visibility) &&
        (f.group === "all" || r.experiment === f.group || r.group === f.group) &&
        (!query ||
          [r.name, r.run_id, r.group ?? "", r.experiment ?? "", r.owner ?? "", ...r.tags].some((t) =>
            t.toLowerCase().includes(query),
          )),
    );
    const dir = sort.dir === "asc" ? 1 : -1;
    return list.sort((a, b) => {
      if (sort.key === "status") return a.status.localeCompare(b.status) * dir;
      if (sort.key === "name") return a.name.localeCompare(b.name) * dir;
      if (sort.key === "last_step") return ((a.last_step ?? -Infinity) - (b.last_step ?? -Infinity)) * dir;
      if (sort.key.startsWith("metric:")) {
        const k = sort.key.slice(7),
          av = meta.byRun.get(a.run_id)?.[k],
          bv = meta.byRun.get(b.run_id)?.[k];
        return av === undefined && bv === undefined
          ? 0
          : av === undefined
            ? 1
            : bv === undefined
              ? -1
              : (av - bv) * dir;
      }
      return (fin(a.updated_at, 0) - fin(b.updated_at, 0)) * dir;
    });
  }, [meta, f.status, f.researcher, f.visibility, f.group, currentSubject, query, sort.key, sort.dir]);

  const topMetrics = useMemo(() => pickTopMetrics(visible, meta.byRun), [visible, meta.byRun]);
  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const allSelected = visible.length > 0 && visible.every((r) => selectedSet.has(r.run_id));

  const columns = useMemo<U.DataColumn<T.RunSummary>[]>(() => {
    const toggleAll = () => {
      const ids = new Set(visible.map((r) => r.run_id));
      setSelectedIds((prev) => (allSelected ? prev.filter((id) => !ids.has(id)) : [...new Set([...prev, ...ids])]));
    };
    return [
      U.col(
        "sel",
        <label className="runs-select-all">
          {U.checkBox("Select all visible runs", allSelected, toggleAll)}
          <span>Select all visible runs</span>
        </label>,
        (r) =>
          U.checkBox(`Select ${r.name} for comparison`, selectedSet.has(r.run_id), () =>
            setSelectedIds((s) => U.toggleList(s, r.run_id)),
          ),
        "H:runs-select-col",
      ),
      U.col("status", "Status", (r) => <RunStatus status={r.status} />, "A:run-status-cell", true),
      U.col(
        "name",
        "Run",
        (r) => (
          <>
            <div className="run-name-row">
              {r.pinned && (
                <span className="run-pinned-star" title="Pinned baseline">
                  <Star size={12} fill="currentColor" aria-hidden="true" />
                </span>
              )}
              {U.tb(r.name, () => onOpenRun(r.run_id), "run-name", { title: r.name })}
              <VisIcon visibility={r.visibility} sharedWith={r.shared_with} />
            </div>
            <div className="run-sub-meta">
              {r.experiment &&
                (r.experiment_id && onOpenExperiment ? (
                  U.tb(r.experiment, () => onOpenExperiment(r.experiment_id!), "run-sub-link")
                ) : (
                  <span>{r.experiment}</span>
                ))}
              {r.group && r.group !== r.experiment && <span>{r.group}</span>}
              {r.attempts > 1 && <span>{r.attempts} attempts</span>}
              <span className="run-id monospace">{r.run_id}</span>
            </div>
          </>
        ),
        "A:run-name-cell",
        true,
      ),
      ...(meta.hasOwner
        ? [
            U.col<T.RunSummary>(
              "owner",
              "Researcher",
              (r) => (r.owner ? (currentSubject && r.owner === currentSubject ? "You" : r.owner) : U.DASH),
              "run-owner-cell",
            ),
          ]
        : []),
      U.col("last_step", "Step", (r) => r.last_step?.toLocaleString() ?? U.DASH, "R:numeric", true),
      ...topMetrics.map((k) =>
        U.col<T.RunSummary>(
          `metric:${k}`,
          k,
          (r) => {
            const v = meta.byRun.get(r.run_id)?.[k];
            return v !== undefined ? <span title={`${k}: ${v}`}>{formatChartValue(v, true)}</span> : U.DASH;
          },
          "R:numeric runs-metric-col",
          true,
        ),
      ),
      U.col(
        "updated",
        "Updated",
        (r) => {
          const iso = updatedIso(r.updated_at);
          if (!iso) return U.DASH;
          const dur = U.fmtDur(r.duration_s);
          return (
            <time dateTime={iso} title={`${formatDateTime(iso)}${dur !== "-" ? `, ran for ${dur}` : ""}`}>
              {formatRelativeTime(iso)}
            </time>
          );
        },
        "nowrap run-updated-cell",
        true,
      ),
    ];
  }, [allSelected, selectedSet, meta, topMetrics, onOpenRun, onOpenExperiment, visible, currentSubject]);

  const err = runsRes.error;
  if (err && (!runs || (err instanceof ApiError && err.status !== undefined && [401, 403, 503].includes(err.status))))
    return <U.TrackingState error={err} onRetry={runsRes.reload} />;
  if (!runs) return <U.LoadingState label="Loading runs" />;
  const refreshFailed =
    err && U.refreshWarn(`Refresh failed; showing last loaded runs. ${err.message}`, err, runsRes.reload);
  if (!runs.length)
    return (
      <div className="page-stack runs-index">
        <U.PageHeading title="Runs" description="Metrics logged from training and evaluation." />
        {refreshFailed}
        <FirstRunGuide projectId={p.projectId} />
      </div>
    );
  const loadedLimit = runsRes.data?.limit ?? RUNS_PAGE,
    atLimit = runs.length >= loadedLimit,
    loadingOlder = loadedLimit < limit && !err;

  const visOpts: U.SelectOpt[] = [
    ["all", "All visibility"],
    ...(currentSubject ? [["mine", "Mine"] as const] : []),
    ...U.VIS_OPTS,
  ];
  const openCompare = () =>
    onCompareRuns ? onCompareRuns(selectedIds) : navigate({ section: "runs", compareIds: selectedIds });

  return (
    <div className="page-stack runs-index">
      <U.PageHeading
        title="Runs"
        description={
          <>
            Select two or more runs to compare.{" "}
            {!err && <span className="live-summary">Updates every 10 seconds.</span>}
          </>
        }
      />
      {refreshFailed}

      {selectedIds.length >= 2 && (
        <div className="collab-compare-bar" role="region" aria-label="Compare selection">
          <span>
            <strong>{selectedIds.length}</strong> runs selected for side-by-side comparison
          </span>
          <div className="collab-compare-bar-actions">
            {U.btn("Clear", () => setSelectedIds([]), { v: "g" })}
            {U.pb(`Compare ${selectedIds.length} runs`, openCompare, { icon: GitCompareArrows })}
          </div>
        </div>
      )}

      <U.Panel className="data-panel">
        {U.filterBar(
          f.q,
          (q) => patchF({ q }),
          "Filter runs",
          "Search runs, researchers or tags…",
          visible.length,
          runs.length,
          <>
            {(meta.running > 0 || f.status === "running") &&
              U.btn(
                `Running (${meta.running.toLocaleString()})`,
                () => patchF({ status: f.status === "running" ? "all" : "running" }),
                { pressed: f.status === "running", cls: f.status === "running" ? "dock-toggle-active" : undefined },
              )}
            {U.srSel("Run status", f.status, (status) => patchF({ status }), [
              ["all", "All statuses"],
              ...meta.statusOpts,
            ])}
            {meta.ownerOpts.length > 0 &&
              U.srSel("Filter by researcher", f.researcher, (researcher) => patchF({ researcher }), [
                ["all", "All researchers"],
                ...meta.ownerOpts,
              ])}
            {U.srSel("Filter by visibility", f.visibility, (visibility) => patchF({ visibility }), visOpts)}
            {meta.groupOpts.length > 0 &&
              U.srSel("Filter by experiment or group", f.group, (group) => patchF({ group }), [
                ["all", "All experiments / groups"],
                ...meta.groupOpts,
              ])}
            <U.CompactSort label="Sort runs by" columns={columns} sort={sort} />
          </>,
        )}
        {U.tbl(visible, columns, (r) => r.run_id, {
          rowCls: (r) => (selectedSet.has(r.run_id) ? "run-row-selected" : undefined),
          sort,
          cls: "runs-table",
          empty: ["No runs match", "Change the filters to find another run."],
        })}
        {atLimit && (
          <div className="runs-limit-note" role="status">
            <span>
              Showing the {runs.length.toLocaleString()} most recent runs. Filters and sorting cover only these.
            </span>
            {loadRunsUpTo &&
              loadedLimit < RUNS_MAX &&
              U.btn(
                loadingOlder ? "Loading older runs…" : "Load older",
                () => {
                  const next = Math.min(RUNS_MAX, loadedLimit + RUNS_PAGE);
                  if (next === limit) runsRes.reload();
                  else setLimit(next);
                },
                { dis: loadingOlder },
              )}
          </div>
        )}
      </U.Panel>
    </div>
  );
}
