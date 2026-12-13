// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { FlaskConical, MessageSquare, Plus, Trophy } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError } from "../api/client";
import { LoadingState } from "../components/PageState";
import { Field, FormError, ModalShell, Panel } from "../components/ui";
import { formatDateTime } from "../lib/format";
import { formatChartValue } from "../lib/metricGrouping";
import { useAsyncAction, usePolledResource } from "../lib/usePolledResource";
import type * as T from "../types";
import * as U from "../components/ui";

export interface ExperimentFormModalProps {
  open: boolean;
  initial?: T.ExperimentRecord | null;
  onClose: () => void;
  onSubmit: (input: T.ExperimentCreateInput) => Promise<void>;
}

const initForm = (i?: T.ExperimentRecord | null) => ({
  name: i?.name ?? "",
  subject: i?.subject ?? "",
  kind: (i?.kind ?? "speedrun") as T.ExperimentKind,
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
  ["speedrun", "Speedrun (timed target leaderboard)"],
  ["experiment", "Experiment (collaborative sweep)"],
] as const;
const GOAL_OPTS = [
  ["min", "Minimize (lower is better)"],
  ["max", "Maximize (higher is better)"],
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

export const kindBadge = (kind: T.ExperimentKind, size = 11) => (
  <span className={`experiment-kind-badge experiment-kind-${kind}`}>
    {kind === "speedrun" ? <Trophy size={size} aria-hidden="true" /> : <FlaskConical size={size} aria-hidden="true" />}
    {kind === "speedrun" ? "Speedrun" : "Experiment"}
  </span>
);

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
    extra?: { required?: boolean; inputMode?: "decimal" },
  ) => (
    <Field label={label}>
      <input
        type="text"
        placeholder={ph}
        value={form[key]}
        disabled={save.busy}
        onChange={(e) => patch({ [key]: e.target.value } as Partial<typeof form>)}
        {...extra}
      />
    </Field>
  );
  const sel = <K extends "kind" | "goal" | "visibility">(
    label: string,
    key: K,
    opts: ReadonlyArray<readonly [string, string]>,
  ) => (
    <Field label={label}>
      <select
        value={form[key]}
        disabled={save.busy}
        onChange={(e) => patch({ [key]: e.target.value } as Partial<typeof form>)}
      >
        {opts.map(([v, text]) => (
          <option key={v} value={v}>
            {text}
          </option>
        ))}
      </select>
    </Field>
  );

  const submit = async () => {
    const name = form.name.trim();
    if (!name) return save.setError("Name is required.");
    let target_value: number | null = null;
    if (form.targetValue.trim()) {
      const n = Number(form.targetValue.trim());
      if (!Number.isFinite(n)) return save.setError("Target value must be a finite number.");
      target_value = n;
    }
    const ok = await save.run(async () => {
      await onSubmit({
        name,
        subject: form.subject.trim(),
        kind: form.kind,
        description: form.description.trim(),
        metric_key: form.metricKey.trim() || null,
        goal: form.goal,
        target_value,
        group_filter: form.groupFilter.trim() || null,
        tag_filter: U.splitCsv(form.tagFilter),
        visibility: form.visibility,
        shared_with: U.splitCsv(form.sharedWith),
      });
      return true;
    }, "Unable to save experiment");
    if (ok) onClose();
  };

  return (
    <ModalShell
      open={open}
      title={initial ? "Edit experiment" : "New experiment / speedrun"}
      subtitle="Track shared runs, speedrun targets, leaderboards, and team breakdowns"
      onClose={onClose}
      busy={save.busy}
      closeLabel="Close experiment dialog"
      bodyClassName="modal-body collab-form-grid"
      footer={
        <>
          {U.btn("Cancel", onClose, { dis: save.busy })}
          {U.pb(save.busy ? "Saving…" : initial ? "Save changes" : "Create", () => void submit(), { dis: save.busy })}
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
        <FormError error={save.error} />
        <div className="collab-form-row">
          {txt("Name", "name", "e.g. NanoGPT Val Loss Speedrun", { required: true })}
          {sel("Kind", "kind", KIND_OPTS)}
        </div>
        <div className="collab-form-row">
          {txt("Subject / track", "subject", "e.g. pretraining, rl-speedrun, alignment")}
          {txt("Run group filter", "groupFilter", "optional run.group match")}
        </div>
        <div className="collab-form-row collab-form-row-three">
          {txt("Primary metric key", "metricKey", "e.g. val/loss or reward/mean")}
          {sel("Goal", "goal", GOAL_OPTS)}
          {txt("Target value", "targetValue", "e.g. 3.28", { inputMode: "decimal" })}
        </div>
        <div className="collab-form-row">
          {sel("Visibility", "visibility", MODAL_VIS_OPTS)}
          {txt("Tag filter (comma-separated)", "tagFilter", "optional tags, e.g. muon, fp8")}
        </div>
        {form.visibility === "shared" && txt("Shared with (comma-separated subjects)", "sharedWith", "alice, bob")}
        <Field label="Description">
          <textarea
            rows={3}
            placeholder="Target criteria, dataset version, hardware constraints, or baseline notes…"
            value={form.description}
            disabled={save.busy}
            onChange={(e) => patch({ description: e.target.value })}
          />
        </Field>
      </form>
    </ModalShell>
  );
}

export interface ExperimentsPageProps {
  loadExperiments: (signal: AbortSignal) => Promise<T.ExperimentRecord[]>;
  loadFeed?: (signal: AbortSignal) => Promise<T.CollaborationFeedResponse>;
  onCreateExperiment: (input: T.ExperimentCreateInput) => Promise<T.ExperimentRecord>;
  onOpenExperiment: (experimentId: string) => void;
  onOpenRun: (runId: string) => void;
  refreshRevision?: number;
}

export function ExperimentsPage(p: ExperimentsPageProps) {
  const { loadExperiments, loadFeed, onCreateExperiment, onOpenExperiment, onOpenRun, refreshRevision = 0 } = p;
  const [f, patchF] = U.usePatch({ kind: "all" as "all" | T.ExperimentKind, subject: "all", vis: "all", q: "" });
  const [creating, setCreating] = useState(false);

  const expRes = usePolledResource(loadExperiments, { refreshRevision });
  const feedRes = usePolledResource(loadFeed, { enabled: Boolean(loadFeed), refreshRevision });
  const experiments = expRes.data,
    feed = feedRes.error ? null : (feedRes.data ?? null);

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

  if (expRes.error && !experiments) {
    if (expRes.error instanceof ApiError && (expRes.error.status === 404 || expRes.error.status === 405))
      return (
        <div className="page-stack">
          <Panel>
            {U.empty(
              "Experiments hub unavailable on this server",
              "Upgrade the control plane to enable collaborative experiments, speedruns, and team notes.",
            )}
          </Panel>
        </div>
      );
    return U.errorPanel(expRes.error, "Unable to load experiments", [{ label: "Retry", onClick: expRes.reload }]);
  }
  if (!experiments) return <LoadingState label="Loading experiments" />;

  return (
    <div className="page-stack">
      <div className="tracking-meta">
        <span>Experiments &amp; speedruns</span>
        <span>{enriched.length} total</span>
        <span>{speedruns} speedruns</span>
      </div>

      <div className="experiments-hub-layout">
        <div className="experiments-main-column">
          <Panel
            title="Experiments & Speedruns"
            subtitle="Shared research tracks, record leaderboards, and collaborative baselines"
            className="data-panel"
            actions={U.pb("New experiment / speedrun", () => setCreating(true), { icon: Plus })}
          >
            {U.filterBar(
              f.q,
              (q) => patchF({ q }),
              "Search experiments",
              "Search name, subject, metric, or owner…",
              visible.length,
              enriched.length,
              U.fsel("Filter experiments by visibility", f.vis, (vis) => patchF({ vis }), [
                ["all", "All visibility"],
                ...U.VIS_OPTS,
              ]),
              U.segmented("Filter by kind", f.kind, (kind) => patchF({ kind }), KIND_FILTERS),
            )}
            {subjects.length > 0 &&
              U.segmented(
                "Subject filters",
                f.subject,
                (v) => patchF((prev) => ({ subject: v !== "all" && prev.subject === v ? "all" : v })),
                [["all", "All subjects"], ...subjects.map((s) => [s, s] as const)],
                { cls: "experiments-subject-bar", itemCls: "metric-subgroup-pill", act: "metric-subgroup-pill-active" },
              )}

            {visible.length ? (
              <div className="experiments-card-grid">
                {visible.map((exp) => (
                  <article key={exp.id} className={`experiment-card experiment-card-${exp.kind}`}>
                    <div className="experiment-card-top">
                      {kindBadge(exp.kind)}
                      {exp.subject && <span className="experiment-subject-pill">{exp.subject}</span>}
                      <U.RunVisibilityBadge visibility={exp.visibility} sharedWith={exp.shared_with} />
                    </div>
                    <h3 className="experiment-card-title">{U.tb(exp.name, () => onOpenExperiment(exp.id))}</h3>
                    {exp.description && <p className="experiment-card-desc">{exp.description}</p>}
                    <div className="experiment-card-target">
                      {exp.metric_key ? (
                        <span className="monospace">
                          {exp.metric_key}{" "}
                          {exp.target_value !== null
                            ? `${exp.goal === "min" ? "≤" : "≥"} ${exp.target_value}`
                            : `(${exp.goal})`}
                        </span>
                      ) : (
                        <span className="muted">No primary metric configured</span>
                      )}
                    </div>
                    {U.tagList(exp.tag_filter, 4)}
                    {exp.leader_value != null && (
                      <div className="experiment-card-leader">
                        <Trophy size={12} aria-hidden="true" />
                        <span>
                          #1{" "}
                          {exp.leader_run_id ? (
                            U.tb(<strong>{exp.leader_owner ?? exp.leader_run_id}</strong>, () =>
                              onOpenRun(exp.leader_run_id!),
                            )
                          ) : (
                            <strong>{exp.leader_owner ?? "unassigned"}</strong>
                          )}{" "}
                          · <span className="monospace">{formatChartValue(exp.leader_value)}</span>
                        </span>
                      </div>
                    )}
                    <div className="experiment-card-footer">
                      <span className="collab-owner-pill">{exp.owner}</span>
                      <span className="experiment-card-counts">
                        {U.plural(exp.run_count ?? 0, "run")}
                        {(exp.running_count ?? 0) > 0 && (
                          <strong className="experiment-live-count"> · {exp.running_count} live</strong>
                        )}
                      </span>
                      {U.btn("Open", () => onOpenExperiment(exp.id))}
                    </div>
                  </article>
                ))}
              </div>
            ) : (
              U.empty(
                enriched.length ? "No experiments match" : "No experiments or speedruns yet",
                enriched.length
                  ? "Change the kind, subject, visibility, or search filter."
                  : "Create your first experiment or speedrun to organize team runs and track leaderboard records.",
              )
            )}
          </Panel>
        </div>

        {feed && (
          <aside className="panel experiments-feed-sidebar" aria-label="Live team feed">
            <div className="panel-header">
              <div>
                <h2>Live team feed</h2>
                <p>Active runs &amp; recent notes</p>
              </div>
            </div>
            <div className="experiments-feed-section">
              <div className="storage-subhead">
                <span>Active runs ({feed.active_runs.length})</span>
              </div>
              {feed.active_runs.length ? (
                <ul className="experiments-feed-list">
                  {feed.active_runs.slice(0, 6).map((r) => (
                    <li key={r.run_id} className="experiments-feed-row">
                      {U.tb(
                        <>
                          <span className="status-dot collab-live-dot" aria-hidden="true" />
                          <span>{r.name}</span>
                        </>,
                        () => onOpenRun(r.run_id),
                        "experiments-feed-link",
                      )}
                      <span className="experiments-feed-meta">
                        {r.owner && <span className="collab-owner-pill">{r.owner}</span>}
                        {r.last_step !== null && <span>step {r.last_step.toLocaleString()}</span>}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="panel-note">No active runs right now.</p>
              )}
            </div>
            <div className="experiments-feed-section">
              <div className="storage-subhead">
                <MessageSquare size={12} aria-hidden="true" />
                <span>Recent notes ({feed.recent_notes.length})</span>
              </div>
              {feed.recent_notes.length ? (
                <ul className="experiments-feed-list">
                  {feed.recent_notes.slice(0, 6).map((n) => (
                    <li key={n.id} className="experiments-feed-note">
                      <div className="experiments-feed-meta">
                        <span className="collab-owner-pill">{n.author}</span>
                        {U.tb(
                          `${n.target_type === "run" ? "run" : "exp"} · ${n.target_id.slice(0, 12)}`,
                          () => (n.target_type === "run" ? onOpenRun(n.target_id) : onOpenExperiment(n.target_id)),
                          "monospace",
                          { title: `Open ${n.target_type} ${n.target_id}` },
                        )}
                        <time dateTime={n.created_at}>{formatDateTime(n.created_at)}</time>
                      </div>
                      {(n.metric_ref || n.step_ref !== null) && (
                        <div className="experiments-feed-note-ref">
                          <span className="monospace">
                            {n.metric_ref ?? "step"}
                            {n.step_ref !== null ? ` @ ${n.step_ref.toLocaleString()}` : ""}
                          </span>
                        </div>
                      )}
                      <p className="experiments-feed-note-body">{n.body}</p>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="panel-note">No recent team notes.</p>
              )}
            </div>
          </aside>
        )}
      </div>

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
