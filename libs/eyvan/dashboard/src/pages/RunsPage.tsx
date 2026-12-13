// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { GitCompareArrows, Star } from "lucide-react";
import { useMemo, useState } from "react";

import { ApiError } from "../api/client";
import { LoadingState } from "../components/PageState";
import { TrackingState } from "../components/TrackingState";
import * as U from "../components/ui";
import { Panel, RunStatusBadge, RunVisibilityBadge, useTableSort, type DataColumn } from "../components/ui";
import { formatDateTime } from "../lib/format";
import { formatChartValue } from "../lib/metricGrouping";
import { usePolledResource } from "../lib/usePolledResource";
import { navigate } from "../routing";
import type * as T from "../types";

export { RunStatusBadge, RunVisibilityBadge } from "../components/ui";

interface RunsPageProps {
  loadRuns: (signal: AbortSignal) => Promise<T.RunSummary[]>;
  onOpenRun: (runId: string) => void;
  onCompareRuns?: (runIds: string[]) => void;
  loadFeed?: (signal: AbortSignal) => Promise<T.CollaborationFeedResponse>;
  onOpenExperiment?: (experimentId: string) => void;
  currentSubject?: string | null;
  refreshRevision?: number;
}

const STD_STATUS = "running finished failed crashed cancelled killed aborted unknown".split(" ");
const PRIO_TOKENS =
  "val/loss eval/loss train/loss loss/policy loss reward/mean mean_reward reward pass_rate accuracy eval return tokens_per_sec sps".split(
    " ",
  );
const NOISY_PFX = ["grad_norm/parameters/", "parameters/", "weights/", "activations/"];

const fin = (v: number | null | undefined, fb: number) => (typeof v === "number" && Number.isFinite(v) ? v : fb);
const fmtUpdated = (t: number) => {
  if (!Number.isFinite(t) || t <= 0) return null;
  const d = new Date(t * 1000);
  return Number.isNaN(d.getTime()) ? null : formatDateTime(d.toISOString());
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
const compactKey = (k: string) => {
  if (k.length <= 24) return k;
  const t = k.split("/").pop() ?? k;
  return k.includes("/") ? `…/${t.length <= 22 ? t : t.slice(-20)}` : `${k.slice(0, 22)}…`;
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
    .slice(0, 3)
    .map(([k]) => k);
}
const topMetric = (run: T.RunSummary): [string, number] | null => {
  const e = Object.entries(numericMetrics(run));
  return e.length ? e.sort(([a], [b]) => keyPrio(a) - keyPrio(b) || a.localeCompare(b))[0] : null;
};

export function RunsPage(p: RunsPageProps) {
  const { loadRuns, onOpenRun, onCompareRuns, loadFeed, onOpenExperiment, currentSubject, refreshRevision = 0 } = p;
  const [f, patchF] = U.usePatch({ q: "", status: "all", researcher: "all", visibility: "all", group: "all" });
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const sort = useTableSort<string>("updated", "desc");

  const runsRes = usePolledResource(loadRuns, { refreshRevision, pollMs: 10_000 });
  const feedRes = usePolledResource(loadFeed, { enabled: Boolean(loadFeed), refreshRevision, pollMs: 10_000 });
  const runs = runsRes.data,
    feed = feedRes.error ? null : (feedRes.data ?? null);

  const meta = useMemo(() => {
    const sorted = runs ? [...runs].sort((a, b) => fin(b.updated_at, 0) - fin(a.updated_at, 0)) : [];
    const byRun = new Map<string, Record<string, number>>(),
      statuses = new Set(STD_STATUS),
      owners = new Set<string>(),
      groups = new Set<string>();
    let unassigned = false,
      hasOwner = false,
      hasGroup = false,
      running = 0;
    for (const r of sorted) {
      byRun.set(r.run_id, numericMetrics(r));
      statuses.add(r.status);
      if (r.owner) {
        owners.add(r.owner);
        hasOwner = true;
      } else unassigned = true;
      if (r.experiment) groups.add(r.experiment);
      if (r.group) {
        groups.add(r.group);
        hasGroup = true;
      }
      if (r.status === "running") running += 1;
    }
    const ownerOpts = [...owners].sort((a, b) => a.localeCompare(b));
    if (unassigned && !owners.has("unassigned")) ownerOpts.push("unassigned");
    return {
      sorted,
      byRun,
      statusOpts: [...statuses],
      ownerOpts,
      groupOpts: [...groups].sort((a, b) => a.localeCompare(b)),
      hasOwner,
      hasGroup,
      running,
    };
  }, [runs]);

  const query = f.q.trim().toLowerCase();
  const visible = useMemo(() => {
    const list = meta.sorted.filter(
      (r) =>
        (f.status === "all" || r.status === f.status) &&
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
      if (sort.key === "duration") return (fin(a.duration_s, -Infinity) - fin(b.duration_s, -Infinity)) * dir;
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

  const columns = useMemo<DataColumn<T.RunSummary>[]>(() => {
    const toggleAll = () => {
      const ids = new Set(visible.map((r) => r.run_id));
      setSelectedIds((prev) => (allSelected ? prev.filter((id) => !ids.has(id)) : [...new Set([...prev, ...ids])]));
    };
    return [
      U.col(
        "sel",
        U.checkBox("Select all visible runs", allSelected, toggleAll),
        (r) =>
          U.checkBox(`Select ${r.name} for comparison`, selectedSet.has(r.run_id), () =>
            setSelectedIds((s) => U.toggleList(s, r.run_id)),
          ),
        "H:runs-select-col",
      ),
      U.col("status", "Status", (r) => <RunStatusBadge status={r.status} />, "A:", true),
      U.col(
        "name",
        "Name",
        (r) => (
          <>
            <div className="run-name-row">
              {r.pinned && (
                <span className="run-pinned-star" title="Pinned baseline">
                  <Star size={12} fill="currentColor" aria-hidden="true" />
                </span>
              )}
              {U.tb(r.name, () => onOpenRun(r.run_id), "run-name", { title: r.name })}
            </div>
            <div className="run-sub-meta">
              <small className="run-id" title={r.run_id}>
                {r.run_id}
              </small>
              {r.experiment &&
                (r.experiment_id && onOpenExperiment ? (
                  U.rb(r.experiment, () => onOpenExperiment(r.experiment_id!), "collab-exp-chip")
                ) : (
                  <span className="collab-exp-chip">{r.experiment}</span>
                ))}
            </div>
          </>
        ),
        "A:run-name-cell",
        true,
      ),
      ...(meta.hasOwner ? [U.col<T.RunSummary>("owner", "Researcher", (r) => U.ownerPill(r.owner))] : []),
      U.col("vis", "Visibility", (r) => <RunVisibilityBadge visibility={r.visibility} sharedWith={r.shared_with} />),
      U.col("last_step", "Last step", (r) => r.last_step?.toLocaleString() ?? U.UNK, "R:numeric", true),
      U.col("duration", "Duration", (r) => U.fmtDur(r.duration_s), "R:numeric nowrap", true),
      ...topMetrics.map((k) =>
        U.col<T.RunSummary>(
          `metric:${k}`,
          compactKey(k),
          (r) => {
            const v = meta.byRun.get(r.run_id)?.[k];
            return v !== undefined ? <span title={`${k}: ${v}`}>{formatChartValue(v, true)}</span> : U.DASH;
          },
          "R:numeric monospace",
          true,
        ),
      ),
      ...(meta.hasGroup ? [U.col<T.RunSummary>("grp", "Group", (r) => r.group ?? "—", "run-group-cell")] : []),
      U.col("att", "Attempts", (r) => r.attempts, "H:numeric"),
      U.col("keys", "Keys", (r) => r.keys_count.toLocaleString(), "H:numeric"),
      U.col("updated", "Updated", (r) => fmtUpdated(r.updated_at) ?? U.UNK, "nowrap", true),
      U.col("tags", "Tags", (r) => U.tagList(r.tags, 2), "run-tags-cell"),
    ];
  }, [allSelected, selectedSet, meta, topMetrics, onOpenRun, onOpenExperiment, visible]);

  const err = runsRes.error;
  if (err && (!runs || (err instanceof ApiError && err.status !== undefined && [401, 403, 503].includes(err.status))))
    return <TrackingState error={err} onRetry={runsRes.reload} />;
  if (!runs) return <LoadingState label="Loading runs" />;

  const visOpts: U.SelectOpt[] = [
    ["all", "All visibility"],
    ...(currentSubject ? [["mine", "Mine"] as const] : []),
    ...U.VIS_OPTS,
  ];
  const openCompare = () =>
    onCompareRuns ? onCompareRuns(selectedIds) : navigate({ section: "runs", compareIds: selectedIds });

  return (
    <div className="page-stack">
      <div className="tracking-meta">
        <span>Run tracking</span>
        <span>{U.plural(runs.length, "run")}</span>
        {meta.running > 0 && <span className="tracking-live-state tracking-live-active">{meta.running} running</span>}
        <span>Refresh · 10s</span>
        <span>Scope · project</span>
      </div>

      {feed &&
        (feed.active_runs.length > 0 || feed.researchers.length > 0) &&
        U.region(
          { aria: "Live team activity", cls: "collab-activity-strip" },
          <>
            <div className="collab-activity-head">
              <span className="collab-activity-label">Live team activity</span>
              {feed.researchers.length > 0 && (
                <div className="collab-researcher-chips" role="group" aria-label="Filter by researcher">
                  {feed.researchers.map((e) => {
                    const act = f.researcher === e.owner;
                    return U.rb(
                      <>
                        <span className="collab-researcher-name">{e.owner}</span>
                        <span className="collab-researcher-stat">{e.total_runs}</span>
                        {e.running_runs > 0 && <span className="collab-researcher-live">{e.running_runs} live</span>}
                      </>,
                      () => patchF({ researcher: act ? "all" : e.owner }),
                      `collab-researcher-chip${act ? " collab-researcher-chip-active" : ""}`,
                      { key: e.owner, pressed: act },
                    );
                  })}
                </div>
              )}
            </div>
            {feed.active_runs.length > 0 && (
              <div className="collab-live-runs-row">
                {feed.active_runs.slice(0, 6).map((live) => {
                  const top = topMetric(live);
                  return U.rb(
                    <>
                      <span className="collab-live-run-top">
                        <span className="status-dot collab-live-dot" aria-hidden="true" />
                        <strong>{live.name}</strong>
                      </span>
                      <span className="collab-live-run-meta">
                        {live.owner && <span className="collab-owner-pill">{live.owner}</span>}
                        {live.last_step !== null && <span>step {live.last_step.toLocaleString()}</span>}
                        {top && (
                          <span className="monospace collab-live-metric" title={`${top[0]}=${top[1]}`}>
                            {compactKey(top[0])}={formatChartValue(top[1], true)}
                          </span>
                        )}
                      </span>
                    </>,
                    () => onOpenRun(live.run_id),
                    "collab-live-run-card",
                    { key: live.run_id, aria: `Inspect live run ${live.name}` },
                  );
                })}
              </div>
            )}
          </>,
        )}

      {err && U.refreshWarn(`Refresh failed; showing last loaded runs. ${err.message}`, err, runsRes.reload)}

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

      <Panel
        title="Runs"
        subtitle="Training and evaluation, across researchers and attempts. Select 2+ runs to compare."
        className="data-panel"
      >
        {U.filterBar(
          f.q,
          (q) => patchF({ q }),
          "Filter runs",
          "Filter name, ID, researcher, group, or tag…",
          visible.length,
          runs.length,
          <>
            {U.fsel("Run status", f.status, (status) => patchF({ status }), [
              ["all", "All statuses"],
              ...meta.statusOpts,
            ])}
            {meta.ownerOpts.length > 0 &&
              U.fsel("Filter by researcher", f.researcher, (researcher) => patchF({ researcher }), [
                ["all", "All researchers"],
                ...meta.ownerOpts,
              ])}
            {U.fsel("Filter by visibility", f.visibility, (visibility) => patchF({ visibility }), visOpts)}
            {meta.groupOpts.length > 0 &&
              U.fsel("Filter by experiment or group", f.group, (group) => patchF({ group }), [
                ["all", "All experiments / groups"],
                ...meta.groupOpts,
              ])}
          </>,
        )}
        {U.tbl(visible, columns, (r) => r.run_id, {
          rowCls: (r) => (selectedSet.has(r.run_id) ? "run-row-selected" : undefined),
          sort,
          cls: "runs-table",
          empty: runs.length
            ? ["No runs match", "Change the filters to find another run."]
            : ["No runs yet", "Log your first run with eyvan.track.start() from a training or evaluation process."],
        })}
      </Panel>
    </div>
  );
}
