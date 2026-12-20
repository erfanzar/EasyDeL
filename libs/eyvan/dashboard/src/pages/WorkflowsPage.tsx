// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  Archive,
  Box,
  ChartNoAxesColumn,
  Code2,
  Cpu,
  Eye,
  GitFork,
  Globe,
  Lock,
  Pencil,
  Play,
  Plus,
  SearchX,
  Users,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { workloadStatus } from "../api/client";
import * as U from "../components/ui";
import { WorkflowRerunDrawer } from "../components/WorkflowRerunDrawer";
import { formatDateTime } from "../lib/format";
import { errorMessageOf } from "../lib/usePolledResource";
import type * as T from "../types";

export interface WorkflowsPageProps {
  loadWorkflows: (options: T.WorkflowListOptions, signal: AbortSignal) => Promise<T.WorkflowListResponse>;
  loadWorkflowDetail: (workflowId: string, signal?: AbortSignal) => Promise<T.WorkflowDetailResponse>;
  loadWorkflowRevisions?: (workflowId: string, signal?: AbortSignal) => Promise<T.WorkflowRevisionsResponse>;
  loadWorkflowRevision?: (
    workflowId: string,
    version: number,
    signal?: AbortSignal,
  ) => Promise<T.WorkflowRevisionResponse>;
  onForkWorkflow: (workflowId: string) => Promise<T.WorkflowForkResponse>;
  onLaunchWorkflow: (workflowId: string, input: T.WorkflowLaunchRequest) => Promise<T.WorkflowLaunchResponse>;
  loadShapes: () => Promise<T.AvailableShape[]>;
  onOpenWorkflow: (workflowId: string) => void;
  onCreateWorkflow: () => void;
  onEditWorkflow: (detail: T.WorkflowDetailResponse) => void;
  onOpenWorkload?: (workloadId: string) => void;
  onNotify?: (message: string) => void;
  canSubmit?: boolean;
  refreshRevision?: number;
}

const MODES: ReadonlyArray<readonly ["" | T.EasyDeLWorkflowMode, string]> = [
  ["", "All modes"],
  ["sft", "SFT"],
  ["preference", "Preference"],
  ["online_rl", "Online RL"],
  ["agent_flow", "AgentFlow"],
  ["distillation", "Distillation"],
  ["reward", "Reward / PRM"],
  ["eval", "Eval"],
  ["serve", "eSurge Serve"],
  ["custom", "Custom"],
];
const SCOPES = [
  ["all", "All visible"],
  ["mine", "Mine"],
  ["shared", "Shared with me"],
  ["team", "Team"],
] as const;

export function WorkflowVisibilityPill({ visibility }: { visibility: T.WorkflowVisibility }) {
  const Icon = visibility === "private" ? Lock : visibility === "shared" ? Users : Globe;
  return (
    <span className={`wf-pill wf-vis-${visibility}`}>
      <Icon size={11} aria-hidden="true" />
      {visibility}
    </span>
  );
}

export function WorkflowRerunModal(p: {
  workflow: T.WorkflowRecord;
  revision: T.WorkflowRevisionRecord;
  revisions: T.WorkflowRevisionSummary[];
  loadRevision?: (v: number, s?: AbortSignal) => Promise<T.WorkflowRevisionResponse>;
  shapes: T.AvailableShape[];
  onClose: () => void;
  onLaunchWorkflow: (id: string, input: T.WorkflowLaunchRequest) => Promise<T.WorkflowLaunchResponse>;
  onNotify?: (msg: string) => void;
  onOpenWorkload?: (id: string) => void;
}) {
  return (
    <WorkflowRerunDrawer
      open
      workflow={p.workflow}
      revision={p.revision}
      revisions={p.revisions}
      loadRevision={p.loadRevision}
      shapes={p.shapes}
      onClose={p.onClose}
      onLaunch={async (input) => {
        const launched = await p.onLaunchWorkflow(p.workflow.id, input);
        p.onNotify?.(`Launched ${p.workflow.name} (v${launched.launch.workflow_version})`);
        if (p.onOpenWorkload && launched.launch.workload_id) p.onOpenWorkload(launched.launch.workload_id);
        return launched;
      }}
    />
  );
}

const DEFAULT_FILTERS = {
  scope: "all" as "all" | "mine" | "shared" | "team",
  mode: "" as "" | T.EasyDeLWorkflowMode,
  trainer: "",
  tag: "",
  q: "",
  archived: false,
};

function WorkflowExample() {
  return (
    <div className="workflow-example" aria-label="Example workflow from model to training to evaluation" role="img">
      {(
        [
          [Box, "Model"],
          [Cpu, "Train"],
          [ChartNoAxesColumn, "Evaluate"],
        ] as const
      ).map(([Icon, label]) => (
        <div key={label}>
          <Icon size={28} strokeWidth={1.6} aria-hidden="true" />
          {label}
        </div>
      ))}
    </div>
  );
}

export function WorkflowsPage(p: WorkflowsPageProps) {
  const { loadWorkflows, loadWorkflowDetail, canSubmit = false, refreshRevision = 0 } = p;
  const [f, update] = U.usePatch({ ...DEFAULT_FILTERS, cursors: [] as string[] });
  const patch = (change: Partial<typeof DEFAULT_FILTERS>) => update({ ...change, cursors: [] });
  const cursor = f.cursors.at(-1);
  const [debouncedQ, setDebouncedQ] = useState("");
  const [busyId, setBusyId] = useState<string | null>(null);
  const [rerun, setRerun] = useState<{
    target: T.WorkflowDetailResponse;
    revs: T.WorkflowRevisionSummary[];
    shapes: T.AvailableShape[];
  } | null>(null);

  useEffect(() => {
    const q = f.q.trim();
    if (!q) {
      setDebouncedQ("");
      return;
    }
    const t = globalThis.setTimeout(() => setDebouncedQ(q), 200);
    return () => globalThis.clearTimeout(t);
  }, [f.q]);

  const res = U.useQuery(
    (s) =>
      loadWorkflows(
        {
          scope: f.scope,
          ...(f.mode ? { mode: f.mode } : {}),
          ...(f.trainer ? { trainer_type: f.trainer } : {}),
          ...(f.tag ? { tag: f.tag } : {}),
          ...(debouncedQ ? { q: debouncedQ } : {}),
          include_archived: f.archived,
          ...(cursor ? { cursor } : {}),
          limit: 100,
        },
        s,
      ),
    [cursor, f.archived, loadWorkflows, f.mode, f.scope, debouncedQ, f.tag, f.trainer],
    { rev: refreshRevision, keep: false },
  );
  const items = res.data?.items ?? [];
  const filtered = Boolean(f.q || debouncedQ || f.mode || f.trainer || f.tag || f.scope !== "all");
  const clearFilters = () => {
    setDebouncedQ("");
    patch(DEFAULT_FILTERS);
  };
  const next = res.data?.next_cursor;
  const empty = !items.length && !filtered && !cursor && !res.error && !res.loading;
  const create = canSubmit && U.pb("New workflow", p.onCreateWorkflow, { icon: Plus, size: 16 });
  const archived = U.check("Include archived", f.archived, (archived) => patch({ archived }), {
    cls: "wf-inline-check",
  });

  const { allTags, allTrainers } = useMemo(() => {
    const tags = new Set<string>(),
      trainers = new Set<string>();
    if (f.trainer) trainers.add(f.trainer);
    for (const wf of items) {
      for (const t of wf.tags) tags.add(t);
      if (wf.trainer_type) trainers.add(wf.trainer_type);
    }
    return { allTags: [...tags].sort(), allTrainers: [...trainers].sort() };
  }, [items, f.trainer]);

  const runCard = (id: string, fn: () => Promise<void>, err: string) => {
    setBusyId(id);
    void fn()
      .catch((e) => p.onNotify?.(errorMessageOf(e, err)))
      .finally(() => setBusyId(null));
  };
  const openRerun = (id: string) =>
    runCard(
      id,
      async () => {
        const [target, shapes, revRes] = await Promise.all([
          loadWorkflowDetail(id),
          p.loadShapes(),
          p.loadWorkflowRevisions ? p.loadWorkflowRevisions(id).catch(() => null) : Promise.resolve(null),
        ]);
        setRerun({ target, shapes, revs: revRes?.revisions ?? [] });
      },
      "Unable to load workflow for rerun",
    );
  const forkWf = (wf: T.WorkflowListResponse["items"][number]) =>
    runCard(
      wf.id,
      async () => {
        const fRes = await p.onForkWorkflow(wf.id);
        p.onNotify?.(`Forked ${wf.name} → ${fRes.workflow.name}`);
        p.onOpenWorkflow(fRes.workflow.id);
      },
      "Unable to fork workflow",
    );

  const rerunWfId = rerun?.target.workflow.id;
  const loadRev = useMemo(
    () =>
      rerunWfId && p.loadWorkflowRevision
        ? (v: number, s?: AbortSignal) => p.loadWorkflowRevision!(rerunWfId, v, s)
        : undefined,
    [p.loadWorkflowRevision, rerunWfId],
  );

  return (
    <div className="page-stack workflow-index" data-testid="workflows-page">
      <div className="index-heading">
        <h1>Workflows</h1>
        {empty ? archived : create}
      </div>
      {!empty && (!res.error || res.data || filtered || cursor || f.archived) && (
        <section className="wf-filter-bar" aria-label="Workflow filters">
          {U.segmented("Workflow scope filter", f.scope, (scope) => patch({ scope }), SCOPES, { cls: "scope-tabs" })}
          <div className="wf-filter-inputs">
            {U.searchBox(f.q, (q) => patch({ q }), "Search workflows", "Search workflows, models, or tags")}
            {U.sel("Filter by mode", f.mode, (v) => patch({ mode: v as "" | T.EasyDeLWorkflowMode }), MODES, {
              sr: true,
            })}
            {U.sel(
              "Filter by trainer",
              f.trainer,
              (trainer) => patch({ trainer }),
              [["", "All trainers"], ...allTrainers],
              { sr: true },
            )}
            {archived}
          </div>
          {allTags.length > 0 || f.tag || (items.length && (filtered || f.archived)) ? (
            <div className="wf-chip-row">
              {f.tag &&
                U.rb(`#${f.tag} ×`, () => patch({ tag: "" }), "filter-tag", {
                  pressed: true,
                  aria: `Remove tag ${f.tag}`,
                })}
              {allTags
                .filter((t) => t !== f.tag)
                .slice(0, 12)
                .map((t) => U.rb(`#${t}`, () => patch({ tag: t }), "filter-tag", { key: t }))}
              {items.length > 0 && (filtered || f.archived) && U.tb("Clear filters", clearFilters)}
            </div>
          ) : null}
        </section>
      )}

      {U.errCard(res.errorMessage, "Unable to load workflows", { retry: res.reload })}
      {res.loading ? (
        <U.LoadingState label="Loading workflows" />
      ) : res.error && !items.length ? null : empty ? (
        <section className="workflow-start">
          <WorkflowExample />
          <h2>{canSubmit ? "Create a workflow" : "No visible workflows"}</h2>
          <p>
            {canSubmit
              ? "Build a reusable EasyDeL pipeline for training, evaluation, or serving."
              : "You can’t create workflows here. Ask a project member to share one with you."}
          </p>
          {create}
        </section>
      ) : !items.length ? (
        <section className="workflow-start no-results">
          <SearchX size={32} aria-hidden="true" />
          <h2>No matching workflows</h2>
          <p>
            {cursor
              ? "This page is empty. Return to the first page to see current results."
              : "Try a different search or clear the current filters."}
          </p>
          {cursor ? U.btn("First page", () => update({ cursors: [] })) : U.btn("Clear filters", clearFilters)}
        </section>
      ) : (
        <div className="workflow-list">
          <div className="workflow-summary">
            <span aria-live="polite">{U.plural(res.data!.total, "workflow")}</span>
            {(cursor || next) && (
              <div>
                {U.btn("Previous", () => update({ cursors: f.cursors.slice(0, -1) }), { dis: !cursor })}
                Page {f.cursors.length + 1}
                {U.btn("Next", () => next && update({ cursors: [...f.cursors, next] }), { dis: !next })}
              </div>
            )}
          </div>
          {items.map((wf) => {
            const busy = busyId === wf.id;
            const steps = [
              wf.model_name ? wf.model_name.split("/").pop()! : "Model",
              wf.trainer_type || wf.mode,
              ...wf.actions.filter((a) => a !== "validate" && a !== "train"),
            ];
            return (
              <article key={wf.id} className="workflow-row" data-testid={`workflow-card-${wf.id}`}>
                <div className="wf-card-top">
                  <div className="wf-card-title-group">
                    {U.rb(wf.name, () => p.onOpenWorkflow(wf.id), "wf-card-title-btn")}
                    <span className="workflow-version">v{wf.latest_version}</span>
                    <WorkflowVisibilityPill visibility={wf.visibility} />
                    {wf.archived && (
                      <span className="wf-pill">
                        <Archive size={10} aria-hidden="true" /> Archived
                      </span>
                    )}
                  </div>
                  {wf.latest_workload_state &&
                    U.badge(wf.latest_workload_state, workloadStatus(wf.latest_workload_state), true)}
                </div>
                {wf.description && <p className="wf-card-desc">{wf.description}</p>}
                <div className="wf-mini-pipeline" aria-label="Pipeline flow summary">
                  {steps.map((s, i) => (
                    <span key={`${s}-${i}`} className="wf-mini-stage">
                      {i > 0 && <span className="wf-mini-arrow">→</span>}
                      <span className="mono">{s}</span>
                    </span>
                  ))}
                  {(wf.has_extensions || (wf.packages_count ?? 0) > 0 || (wf.hooks_count ?? 0) > 0) && (
                    <span className="wf-pill wf-pill-hook" title="Includes custom Git repo or Python hooks">
                      <Code2 size={11} aria-hidden="true" /> Custom Python / Repo
                    </span>
                  )}
                </div>
                <dl className="wf-card-meta wf-row-facts">
                  <div>
                    <dt>Owner</dt>
                    <dd>{wf.owner}</dd>
                  </div>
                  <div>
                    <dt>Launches</dt>
                    <dd>{wf.launch_count}</dd>
                  </div>
                  <div>
                    <dt>Forks</dt>
                    <dd>{wf.fork_count}</dd>
                  </div>
                  <div>
                    <dt>Updated</dt>
                    <dd>{formatDateTime(wf.updated_at)}</dd>
                  </div>
                  {wf.tags.length > 0 && (
                    <div>
                      <dt>Tags</dt>
                      <dd>{wf.tags.map((t) => `#${t}`).join(" ")}</dd>
                    </div>
                  )}
                </dl>
                {wf.forked_from_id && (
                  <div className="wf-card-lineage">
                    <GitFork size={11} aria-hidden="true" />
                    <span>
                      Forked from{" "}
                      {U.tb(`${wf.forked_from_id}@v${wf.forked_from_version ?? 1}`, () =>
                        p.onOpenWorkflow(wf.forked_from_id!),
                      )}
                    </span>
                  </div>
                )}
                <div className="wf-card-actions">
                  {canSubmit &&
                    !wf.archived &&
                    U.btn("Rerun", () => openRerun(wf.id), { icon: Play, dis: busy, size: 12 })}
                  {canSubmit && U.btn("Fork", () => forkWf(wf), { v: "g", icon: GitFork, dis: busy })}
                  {wf.can_manage &&
                    U.btn(
                      "Edit in Graph",
                      () =>
                        runCard(
                          wf.id,
                          async () => p.onEditWorkflow(await loadWorkflowDetail(wf.id)),
                          "Unable to load workflow editor",
                        ),
                      { v: "g", icon: Pencil, dis: busy },
                    )}
                  {U.btn("Inspect", () => p.onOpenWorkflow(wf.id), { v: "g", icon: Eye })}
                </div>
              </article>
            );
          })}
        </div>
      )}

      {rerun && (
        <WorkflowRerunModal
          workflow={rerun.target.workflow}
          revision={rerun.target.latest_revision}
          revisions={rerun.revs}
          loadRevision={loadRev}
          shapes={rerun.shapes}
          onClose={() => setRerun(null)}
          onLaunchWorkflow={p.onLaunchWorkflow}
          onNotify={p.onNotify}
          onOpenWorkload={p.onOpenWorkload}
        />
      )}
    </div>
  );
}
