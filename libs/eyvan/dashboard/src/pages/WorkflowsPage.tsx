// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Archive, Code2, Eye, GitFork, Globe, Lock, Pencil, Play, Plus, Users } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { workloadStatus } from "../api/client";
import { ErrorCard } from "../components/ErrorCard";
import { LoadingState } from "../components/PageState";
import { StatusBadge } from "../components/StatusBadge";
import { WorkflowRerunDrawer } from "../components/WorkflowRerunDrawer";
import { Panel } from "../components/ui";
import { formatDateTime } from "../lib/format";
import { errorMessageOf } from "../lib/usePolledResource";
import type * as T from "../types";
import * as U from "../components/ui";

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

export function WorkflowsPage(p: WorkflowsPageProps) {
  const { loadWorkflows, loadWorkflowDetail, canSubmit = false, refreshRevision = 0 } = p;
  const [f, patch] = U.usePatch({
    scope: "all" as "all" | "mine" | "shared" | "team",
    mode: "" as "" | T.EasyDeLWorkflowMode,
    trainer: "",
    tag: "",
    q: "",
    archived: false,
  });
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
          limit: 100,
        },
        s,
      ),
    [f.archived, loadWorkflows, f.mode, f.scope, debouncedQ, f.tag, f.trainer],
    { rev: refreshRevision },
  );
  const items = res.data?.items ?? [];

  const { allTags, allTrainers } = useMemo(() => {
    const tags = new Set<string>(),
      trainers = new Set<string>();
    for (const wf of items) {
      for (const t of wf.tags) tags.add(t);
      if (wf.trainer_type) trainers.add(wf.trainer_type);
    }
    return { allTags: [...tags].sort(), allTrainers: [...trainers].sort() };
  }, [items]);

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
    <div className="page-stack" data-testid="workflows-page">
      <section className="panel inf-topbar">
        <div className="inf-topbar-left">
          <div className="inf-topbar-title">
            <h2>EasyDeL Workflows</h2>
            <span className="inf-topbar-count tabular">{U.plural(items.length, "workflow")}</span>
          </div>
          <div className="inf-topbar-endpoint">
            Reusable visual training, RL, eval, and serving pipelines with custom repos@hash, hooks, and 1-click rerun.
          </div>
        </div>
        {canSubmit && (
          <div className="inf-topbar-actions">
            {U.pb("New EasyDeL Workflow", p.onCreateWorkflow, { icon: Plus, size: 13 })}
          </div>
        )}
      </section>

      {U.region(
        { aria: "Workflow filters", cls: "wf-filter-bar" },
        <>
          {U.segmented("Workflow scope filter", f.scope, (scope) => patch({ scope }), SCOPES)}
          <div className="wf-filter-inputs">
            {U.searchBox(f.q, (q) => patch({ q }), "Search workflows", "Search name, model, trainer, tags…")}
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
            <label className="wf-inline-check">
              <input type="checkbox" checked={f.archived} onChange={(e) => patch({ archived: e.target.checked })} />
              <span>Archived</span>
            </label>
          </div>
          {allTags.length > 0 && (
            <div className="wf-chip-row">
              {f.tag && U.rb(`tag: ${f.tag} ×`, () => patch({ tag: "" }), "wf-pill wf-pill-flow")}
              {allTags
                .filter((t) => t !== f.tag)
                .slice(0, 12)
                .map((t) => U.rb(`#${t}`, () => patch({ tag: t }), "wf-pill wf-pill-clickable", { key: t }))}
            </div>
          )}
        </>,
      )}

      {res.errorMessage && (
        <ErrorCard error={res.errorMessage} context={{ fallbackTitle: "Unable to load workflows" }} />
      )}

      {res.loading && !items.length ? (
        <LoadingState label="Loading workflows" />
      ) : !items.length ? (
        <Panel className="data-panel">
          {U.empty(
            "No EasyDeL workflows match these filters",
            canSubmit
              ? "Click New EasyDeL Workflow above to build a visual pipeline with custom Git repos, Python hooks, and one-click reruns."
              : "No workflows are currently visible in this project scope.",
          )}
        </Panel>
      ) : (
        <div className="wf-card-grid">
          {items.map((wf) => {
            const busy = busyId === wf.id;
            const steps = [
              wf.model_name ? wf.model_name.split("/").pop()! : "Model",
              (wf.trainer_type || wf.mode).toUpperCase(),
              ...wf.actions.filter((a) => a !== "validate" && a !== "train"),
            ];
            return (
              <article
                key={wf.id}
                className={`panel wf-card${wf.archived ? " wf-card-archived" : ""}`}
                data-testid={`workflow-card-${wf.id}`}
              >
                <div className="wf-card-top">
                  <div className="wf-card-title-group">
                    {U.rb(wf.name, () => p.onOpenWorkflow(wf.id), "wf-card-title-btn")}
                    <span className="wf-pill wf-pill-flow">v{wf.latest_version}</span>
                    <WorkflowVisibilityPill visibility={wf.visibility} />
                    {wf.archived && (
                      <span className="wf-pill">
                        <Archive size={10} aria-hidden="true" /> archived
                      </span>
                    )}
                  </div>
                  {wf.latest_workload_state && (
                    <StatusBadge
                      value={wf.latest_workload_state}
                      tone={workloadStatus(wf.latest_workload_state)}
                      chip
                    />
                  )}
                </div>
                {wf.description && <p className="wf-card-desc">{wf.description}</p>}
                <div className="wf-mini-pipeline" aria-label="Pipeline flow summary">
                  {steps.map((s, i) => (
                    <span key={`${s}-${i}`} className="wf-mini-stage">
                      {i > 0 && <span className="wf-mini-arrow">→</span>}
                      <span className="wf-pill wf-pill-model">{s}</span>
                    </span>
                  ))}
                  {(wf.has_extensions || (wf.packages_count ?? 0) > 0 || (wf.hooks_count ?? 0) > 0) && (
                    <span className="wf-pill wf-pill-hook" title="Includes custom Git repo or Python hooks">
                      <Code2 size={11} aria-hidden="true" /> Custom Python / Repo
                    </span>
                  )}
                </div>
                <div className="wf-card-meta">
                  <span>
                    owner: <strong>{wf.owner}</strong>
                  </span>
                  <span>· {U.plural(wf.launch_count, "launch", "launches")}</span>
                  <span>· {U.plural(wf.fork_count, "fork")}</span>
                  <span>· updated {formatDateTime(wf.updated_at)}</span>
                </div>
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
                {wf.tags.length > 0 && (
                  <div className="wf-chip-row">
                    {wf.tags.map((t) => (
                      <span key={t} className="wf-pill">
                        #{t}
                      </span>
                    ))}
                  </div>
                )}
                <div className="wf-card-actions">
                  {canSubmit &&
                    !wf.archived &&
                    U.pb("Rerun", () => openRerun(wf.id), { icon: Play, dis: busy, size: 12 })}
                  {canSubmit && U.btn("Fork", () => forkWf(wf), { icon: GitFork, dis: busy })}
                  {wf.can_manage &&
                    U.btn(
                      "Edit in Graph",
                      () =>
                        runCard(
                          wf.id,
                          async () => p.onEditWorkflow(await loadWorkflowDetail(wf.id)),
                          "Unable to load workflow editor",
                        ),
                      { icon: Pencil, dis: busy },
                    )}
                  {U.btn("Inspect", () => p.onOpenWorkflow(wf.id), { icon: Eye })}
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
