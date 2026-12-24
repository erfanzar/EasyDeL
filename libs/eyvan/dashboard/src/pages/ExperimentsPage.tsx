// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Plus } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError } from "../api/client";
import { VisIcon } from "../components/TrackingMeta";
import * as U from "../components/ui";
import { formatDurationSeconds, formatRelativeTime } from "../lib/format";
import { formatChartValue } from "../lib/metricGrouping";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import "../styles/analysis.css";

/** Time to target. Short times keep their seconds, because speedruns are ranked on them. */
export const formatTargetTime = (seconds: number) =>
  seconds < 600 ? `${Math.round(seconds)} s` : formatDurationSeconds(seconds);

export interface ExperimentFormModalProps {
  open: boolean;
  initial?: T.ExperimentRecord | null;
  onClose: () => void;
  onSubmit: (input: T.ExperimentCreateInput) => Promise<void>;
}

const initForm = (i?: T.ExperimentRecord | null) => ({
  name: i?.name ?? "",
  subject: i?.subject ?? "",
  kind: (i?.kind ?? "experiment") as T.ExperimentKind,
  metricKey: i?.metric_key ?? "",
  goal: (i?.goal ?? "min") as T.ExperimentGoal,
  targetValue: i?.target_value != null ? String(i.target_value) : "",
  groupFilter: i?.group_filter ?? "",
  tagFilter: (i?.tag_filter ?? []).join(", "),
  visibility: (i?.visibility ?? "team") as T.RunVisibility,
  sharedWith: (i?.shared_with ?? []).join(", "),
  description: i?.description ?? "",
});

const KIND_OPTS = [
  ["experiment", "Best value"],
  ["speedrun", "Time to reach a target (speedrun)"],
] as const;
const GOAL_OPTS = [
  ["min", "Lower is better"],
  ["max", "Higher is better"],
] as const;
const MODAL_VIS_OPTS = [
  ["team", "Team (all project members)"],
  ["shared", "Shared (specific collaborators)"],
  ["private", "Private (only owner & admins)"],
] as const;
const KIND_FILTERS = [
  ["all", "All"],
  ["speedrun", "Speedruns"],
  ["experiment", "Experiments"],
] as const;

export function ExperimentFormModal({ open, initial, onClose, onSubmit }: ExperimentFormModalProps) {
  const [form, patch, setForm] = U.usePatch(() => initForm(initial));
  const save = useAsyncAction(),
    prevKey = useRef<string | null>(null),
    openKey = open ? (initial?.id ?? "__new__") : null;

  useEffect(() => {
    if (openKey && prevKey.current !== openKey) {
      setForm(initForm(initial));
      save.clearError();
    }
    prevKey.current = openKey;
  }, [openKey, initial, setForm, save.clearError]);

  const txt = (
    label: string,
    key: keyof typeof form,
    ph: string,
    extra?: { required?: boolean; inputMode?: "decimal"; hint?: string },
  ) =>
    U.inp(label, form[key], (v) => patch({ [key]: v } as Partial<typeof form>), {
      type: "text",
      ph,
      disabled: save.busy,
      ...extra,
    });
  const sel = <K extends "kind" | "goal" | "visibility">(label: string, key: K, opts: readonly U.SelectOpt[]) =>
    U.fieldSel(label, form[key], (v) => patch({ [key]: v } as Partial<typeof form>), opts, { disabled: save.busy });

  const speedrun = form.kind === "speedrun";
  // The plane ranks by time whenever a target is stored, so a saved target stays visible and editable.
  const showTarget = speedrun || initial?.target_value != null;

  const submit = async () => {
    const name = form.name.trim();
    if (!name) return save.setError("Name is required.");
    const metric_key = form.metricKey.trim() || null;
    const rawTarget = showTarget ? form.targetValue.trim() : "";
    const target_value = rawTarget ? Number(rawTarget) : null;
    if (target_value !== null && !Number.isFinite(target_value))
      return save.setError("Target value must be a finite number.");
    if (speedrun && !metric_key) return save.setError("A speedrun needs a metric. Enter the metric runs must reach.");
    if (speedrun && target_value === null)
      return save.setError("A speedrun needs a target value. Enter the value runs race to reach.");
    const ok = await save.run(async () => {
      await onSubmit({
        name,
        subject: form.subject.trim(),
        kind: form.kind,
        description: form.description.trim(),
        metric_key,
        goal: form.goal,
        target_value,
        group_filter: form.groupFilter.trim() || null,
        tag_filter: U.csv(form.tagFilter),
        visibility: form.visibility,
        shared_with: U.csv(form.sharedWith),
      });
      return true;
    }, "Unable to save experiment");
    if (ok) onClose();
  };

  return (
    <U.ModalShell
      open={open}
      title={initial ? "Edit experiment" : "New experiment"}
      subtitle="Group your team's runs and rank them on one metric"
      onClose={onClose}
      busy={save.busy}
      closeLabel="Close experiment dialog"
      bodyClassName="modal-body collab-form-grid"
      footer={
        <>
          {U.btn("Cancel", onClose, { dis: save.busy })}
          {U.pb(save.busy ? "Saving…" : initial ? "Save changes" : "Create experiment", () => void submit(), {
            dis: save.busy,
          })}
        </>
      }
    >
      <form
        className="collab-form-grid"
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <U.FormError error={save.error} />
        <div className="collab-form-row">
          {txt("Name", "name", "e.g. NanoGPT validation loss", { required: true })}
          {txt("Track", "subject", "e.g. pretraining, alignment")}
        </div>
        {sel("Rank runs by", "kind", KIND_OPTS)}
        <div className={U.cx("collab-form-row", showTarget && "collab-form-row-three")}>
          {txt("Metric", "metricKey", "e.g. val/loss or reward/mean", {
            required: speedrun,
            hint: speedrun ? undefined : "Without a metric, the newest runs come first.",
          })}
          {sel("Goal", "goal", GOAL_OPTS)}
          {showTarget &&
            txt("Target value", "targetValue", "e.g. 3.28", {
              inputMode: "decimal",
              required: speedrun,
              hint: speedrun ? undefined : "Runs that reach it rank first, by time. Clear it to rank by best value.",
            })}
        </div>
        <div className="collab-form-row">
          {txt("Run group filter", "groupFilter", "optional, matches a run's group")}
          {txt("Tag filter (comma-separated)", "tagFilter", "optional tags, e.g. muon, fp8")}
        </div>
        {sel("Visibility", "visibility", MODAL_VIS_OPTS)}
        {form.visibility === "shared" && txt("Shared with (comma-separated users)", "sharedWith", "alice, bob")}
        <U.Field label="Description">
          <textarea
            rows={3}
            placeholder="Target criteria, dataset version, hardware constraints, or baseline notes…"
            value={form.description}
            disabled={save.busy}
            onChange={(e) => patch({ description: e.target.value })}
          />
        </U.Field>
      </form>
    </U.ModalShell>
  );
}

export interface ExperimentsPageProps {
  loadExperiments: (signal: AbortSignal) => Promise<T.ExperimentRecord[]>;
  loadFeed?: (signal: AbortSignal) => Promise<T.CollaborationFeedResponse>;
  /** Gives speedruns their fastest run. The experiment list itself only carries the best metric value. */
  loadLeaderboard?: (experimentId: string, signal: AbortSignal) => Promise<T.ExperimentLeaderboardResponse>;
  onCreateExperiment: (input: T.ExperimentCreateInput) => Promise<T.ExperimentRecord>;
  onOpenExperiment: (experimentId: string) => void;
  onOpenRun: (runId: string) => void;
  refreshRevision?: number;
}

export function ExperimentsPage(p: ExperimentsPageProps) {
  const { loadExperiments, loadFeed, loadLeaderboard, onCreateExperiment, onOpenExperiment, onOpenRun } = p;
  const refreshRevision = p.refreshRevision ?? 0;
  const [f, patchF] = U.usePatch({ kind: "all" as "all" | T.ExperimentKind, subject: "all", vis: "all", q: "" });
  const [creating, setCreating] = useState(false);

  const expRes = U.useQuery((s) => loadExperiments(s), [loadExperiments], { rev: refreshRevision });
  const feedRes = U.useQuery((s) => loadFeed!(s), [loadFeed], { enabled: Boolean(loadFeed), rev: refreshRevision });
  const experiments = expRes.data,
    feed = feedRes.error ? null : (feedRes.data ?? null);
  const speedrunIds = (experiments ?? [])
    .filter((e) => e.kind === "speedrun" && e.metric_key && e.target_value !== null)
    .map((e) => e.id);
  // One board at a time: each one makes the plane read every matching run's series.
  const fastest = U.useQuery(
    async (signal) => {
      const leaders = new Map<string, T.ExperimentLeaderboardEntry | null>();
      for (const id of speedrunIds) {
        try {
          const board = await loadLeaderboard!(id, signal);
          if (board.tracker_available) leaders.set(id, board.entries.find((e) => e.reached_target) ?? null);
        } catch (error) {
          if (signal.aborted) throw error;
        }
      }
      return leaders;
    },
    [loadLeaderboard, speedrunIds.join(",")],
    { enabled: Boolean(loadLeaderboard && speedrunIds.length), rev: refreshRevision, keep: true },
  ).data;

  const { enriched, subjects, speedruns } = useMemo(() => {
    if (!experiments) return { enriched: [] as T.ExperimentRecord[], subjects: [] as string[], speedruns: 0 };
    const byId = new Map((feed?.experiments ?? []).map((i) => [i.id, i])),
      subj = new Set<string>();
    let sr = 0;
    const list = experiments.map((e) => {
      const m = byId.has(e.id) ? { ...e, ...byId.get(e.id)! } : e;
      if (m.subject) subj.add(m.subject);
      if (m.kind === "speedrun") sr += 1;
      return m;
    });
    return { enriched: list, subjects: [...subj].sort((a, b) => a.localeCompare(b)), speedruns: sr };
  }, [experiments, feed]);

  const visible = useMemo(() => {
    const q = f.q.trim().toLowerCase();
    return enriched.filter(
      (e) =>
        (f.kind === "all" || e.kind === f.kind) &&
        (f.subject === "all" || e.subject === f.subject) &&
        (f.vis === "all" || e.visibility === f.vis) &&
        (!q ||
          [e.name, e.subject, e.description, e.owner, e.metric_key ?? "", e.group_filter ?? ""].some((t) =>
            t.toLowerCase().includes(q),
          )),
    );
  }, [enriched, f]);

  const columns = useMemo<U.DataColumn<T.ExperimentRecord>[]>(
    () => [
      U.col(
        "name",
        "Experiment",
        (exp) => (
          <>
            <div className="run-name-row">
              {U.tb(exp.name, () => onOpenExperiment(exp.id), "run-name", {
                title: exp.description ? `${exp.name}\n${exp.description}` : exp.name,
              })}
              {exp.kind === "speedrun" && <span className="experiment-kind-text">Speedrun</span>}
              <VisIcon visibility={exp.visibility} sharedWith={exp.shared_with} />
            </div>
            {exp.subject && (
              <div className="run-sub-meta">
                <span>{exp.subject}</span>
              </div>
            )}
          </>
        ),
        "run-name-cell",
      ),
      U.col("metric", "Goal", (exp) =>
        exp.metric_key ? (
          <span className="experiment-row-target">
            {exp.metric_key}{" "}
            {exp.target_value !== null
              ? `${exp.goal === "min" ? "≤" : "≥"} ${exp.target_value}`
              : exp.goal === "min"
                ? "(lower is better)"
                : "(higher is better)"}
          </span>
        ) : (
          <span className="muted">No metric set</span>
        ),
      ),
      U.col("leader", "Leader", (exp) => {
        const leader = (value: string, owner?: string | null, runId?: string | null, label?: string) => (
          <span className="experiment-row-leader">
            {label && <span className="muted">{label}</span>}
            <strong>{value}</strong>
            {runId ? U.tb(owner ?? runId, () => onOpenRun(runId), "run-sub-link") : (owner ?? "unassigned")}
          </span>
        );
        const first = exp.kind === "speedrun" ? fastest?.get(exp.id) : undefined;
        if (first === null) return <span className="muted">Target not reached yet</span>;
        if (first) {
          const time = first.time_to_target_s;
          return leader(time === null ? "Time not recorded" : formatTargetTime(time), first.owner, first.run_id);
        }
        if (exp.leader_value == null) return U.DASH;
        return leader(
          formatChartValue(exp.leader_value),
          exp.leader_owner,
          exp.leader_run_id,
          exp.kind === "speedrun" ? "Best value" : undefined,
        );
      }),
      U.col(
        "runs",
        "Runs",
        (exp) =>
          `${(exp.run_count ?? 0).toLocaleString()}${(exp.running_count ?? 0) > 0 ? `, ${exp.running_count} running` : ""}`,
        "nowrap",
      ),
      U.col("owner", "Owner", (exp) => exp.owner || U.DASH),
    ],
    [onOpenExperiment, onOpenRun, fastest],
  );

  if (expRes.error && !experiments) {
    if (expRes.error instanceof ApiError && (expRes.error.status === 404 || expRes.error.status === 405))
      return (
        <div className="page-stack">
          <U.Panel>
            {U.empty(
              "Experiments hub unavailable on this server",
              "Upgrade the control plane to enable collaborative experiments, speedruns, and team notes.",
            )}
          </U.Panel>
        </div>
      );
    return U.errCard(expRes.error, "Unable to load experiments", {
      panel: true,
      actions: [{ label: "Retry", onClick: expRes.reload }],
    });
  }
  if (!experiments) return <U.LoadingState label="Loading experiments" />;
  const notes = feed?.recent_notes.slice(0, 5) ?? [];

  return (
    <div className="page-stack">
      <U.PageHeading
        title="Experiments"
        description={`${U.plural(enriched.length - speedruns, "experiment")} and ${U.plural(speedruns, "speedrun")}`}
        actions={U.pb("New experiment", () => setCreating(true), { icon: Plus })}
      />
      <U.Panel className="data-panel">
        {U.filterBar(
          f.q,
          (q) => patchF({ q }),
          "Search experiments",
          "Search experiments…",
          visible.length,
          enriched.length,
          U.srSel("Filter experiments by visibility", f.vis, (vis) => patchF({ vis }), [
            ["all", "All visibility"],
            ...U.VIS_OPTS,
          ]),
          U.segmented("Filter by kind", f.kind, (kind) => patchF({ kind }), KIND_FILTERS),
        )}
        {subjects.length > 0 &&
          U.segmented(
            "Track filters",
            f.subject,
            (v) => patchF((prev) => ({ subject: v !== "all" && prev.subject === v ? "all" : v })),
            [["all", "All tracks"], ...subjects.map((s) => [s, s] as const)],
            { cls: "experiments-subject-bar", itemCls: "metric-subgroup-pill", act: "metric-subgroup-pill-active" },
          )}

        {U.tbl(visible, columns, (e) => e.id, {
          cls: "experiments-table",
          empty: enriched.length
            ? ["No experiments match", "Change the kind, track, visibility, or search filter."]
            : [
                "No experiments yet",
                "Create one to group team runs and rank them by best value, or by time to reach a target.",
              ],
        })}
      </U.Panel>

      {notes.length > 0 && (
        <section className="experiments-recent-notes" aria-label="Recent notes">
          <h2>Recent notes</h2>
          <ul>
            {notes.map((n) => (
              <li key={n.id}>
                <p className="experiments-note-body">{n.body}</p>
                <div className="run-sub-meta">
                  <span>{n.author}</span>
                  {U.tb(
                    n.target_type === "run" ? `Run ${n.target_id}` : `Experiment ${n.target_id}`,
                    () => (n.target_type === "run" ? onOpenRun(n.target_id) : onOpenExperiment(n.target_id)),
                    "run-sub-link",
                    { title: `Open ${n.target_type} ${n.target_id}` },
                  )}
                  {(n.metric_ref || n.step_ref !== null) && (
                    <span className="monospace">
                      {n.metric_ref ?? "step"}
                      {n.step_ref !== null ? ` @ ${n.step_ref.toLocaleString()}` : ""}
                    </span>
                  )}
                  <time dateTime={n.created_at}>{formatRelativeTime(n.created_at)}</time>
                </div>
              </li>
            ))}
          </ul>
        </section>
      )}

      <ExperimentFormModal
        open={creating}
        onClose={() => setCreating(false)}
        onSubmit={async (input) => {
          const c = await onCreateExperiment(input);
          expRes.setData((prev) => [c, ...(prev ?? [])]);
        }}
      />
    </div>
  );
}
