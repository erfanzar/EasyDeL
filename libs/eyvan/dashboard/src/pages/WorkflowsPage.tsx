// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  Archive,
  ArchiveRestore,
  Box,
  ChartNoAxesColumn,
  Cpu,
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
import { ActionMenu, type ActionMenuItem } from "../components/ActionMenu";
import { WORKFLOW_MODES, workflowTypeLabel } from "../components/easydel/workflowModes";
import * as U from "../components/ui";
import { WorkflowRerunDrawer } from "../components/WorkflowRerunDrawer";
import { formatDateTime, titleCase } from "../lib/format";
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
  /** Archive and Unarchive appear in the row menu only when both of these are given, so archiving can be undone. */
  onDeleteWorkflow?: (workflowId: string) => Promise<T.WorkflowDeleteResponse>;
  onPatchWorkflow?: (workflowId: string, patch: T.WorkflowPatchRequest) => Promise<T.WorkflowPatchResponse>;
  loadShapes: () => Promise<T.AvailableShape[]>;
  onOpenWorkflow: (workflowId: string) => void;
  onCreateWorkflow: () => void;
  onEditWorkflow: (detail: T.WorkflowDetailResponse) => void;
  onOpenWorkload?: (workloadId: string) => void;
  onNotify?: (message: string) => void;
  canSubmit?: boolean;
  refreshRevision?: number;
}

const TYPES: ReadonlyArray<readonly ["" | T.EasyDeLWorkflowMode, string]> = [["", "All types"], ...WORKFLOW_MODES];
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
      {titleCase(visibility)}
    </span>
  );
}

/** The workload state a launch reached, in the same words the Workloads pages use. */
export function LaunchState({ state }: { state: string }) {
  const status = workloadStatus(state);
  return U.badge(status, status, true);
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
  const { loadWorkflows, loadWorkflowDetail, onDeleteWorkflow, onPatchWorkflow, canSubmit = false } = p;
  const [f, update] = U.usePatch({ ...DEFAULT_FILTERS, cursors: [] as string[] });
  const patch = (change: Partial<typeof DEFAULT_FILTERS>) => update({ ...change, cursors: [] });
  const cursor = f.cursors.at(-1);
  const [debouncedQ, setDebouncedQ] = useState("");
  const [busyId, setBusyId] = useState<string | null>(null);
  const [justArchived, setJustArchived] = useState<T.WorkflowRecord | null>(null);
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
    { rev: p.refreshRevision ?? 0, keep: false },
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
    const tags = new Set(f.tag ? [f.tag] : []),
      trainers = new Set(f.trainer ? [f.trainer] : []);
    for (const wf of items) {
      for (const t of wf.tags) tags.add(t);
      if (wf.trainer_type) trainers.add(wf.trainer_type);
    }
    return { allTags: [...tags].sort(), allTrainers: [...trainers].sort() };
  }, [items, f.tag, f.trainer]);

  const runRow = (id: string, fn: () => Promise<void>, err: string) => {
    setBusyId(id);
    void fn()
      .catch((e) => p.onNotify?.(errorMessageOf(e, err)))
      .finally(() => setBusyId(null));
  };
  const openLaunch = (id: string) =>
    runRow(
      id,
      async () => {
        const [target, shapes, revRes] = await Promise.all([
          loadWorkflowDetail(id),
          p.loadShapes(),
          p.loadWorkflowRevisions ? p.loadWorkflowRevisions(id).catch(() => null) : Promise.resolve(null),
        ]);
        setRerun({ target, shapes, revs: revRes?.revisions ?? [] });
      },
      "Unable to load this workflow",
    );
  const forkWf = (wf: T.WorkflowRecord) =>
    runRow(
      wf.id,
      async () => {
        const fRes = await p.onForkWorkflow(wf.id);
        p.onNotify?.(`Forked ${wf.name} to ${fRes.workflow.name}`);
        p.onOpenWorkflow(fRes.workflow.id);
      },
      "Unable to fork workflow",
    );

  const menuItems = (wf: T.WorkflowRecord): ActionMenuItem[] => {
    const list: ActionMenuItem[] = [];
    if (wf.can_manage)
      list.push({
        label: "Edit",
        icon: Pencil,
        onSelect: () =>
          runRow(
            wf.id,
            async () => p.onEditWorkflow(await loadWorkflowDetail(wf.id)),
            "Unable to load workflow editor",
          ),
      });
    if (canSubmit) list.push({ label: "Fork", icon: GitFork, onSelect: () => forkWf(wf) });
    if (wf.can_manage && onDeleteWorkflow && onPatchWorkflow)
      list.push(
        wf.archived
          ? { label: "Unarchive", icon: ArchiveRestore, onSelect: () => unarchive(wf, onPatchWorkflow) }
          : {
              label: "Archive",
              icon: Archive,
              onSelect: () =>
                runRow(
                  wf.id,
                  async () => {
                    await onDeleteWorkflow(wf.id);
                    setJustArchived(wf);
                    res.reload();
                  },
                  "Unable to archive workflow",
                ),
            },
      );
    return list;
  };
  const unarchive = (wf: T.WorkflowRecord, send: NonNullable<typeof onPatchWorkflow>) =>
    runRow(
      wf.id,
      async () => {
        await send(wf.id, { archived: false });
        setJustArchived(null);
        p.onNotify?.(`Unarchived ${wf.name}`);
        res.reload();
      },
      "Unable to unarchive workflow",
    );

  const columns = U.cols<T.WorkflowRecord>([
    [
      "name",
      "Name",
      (wf) => (
        <span className="wf-name-cell">
          {U.rb(wf.name, () => p.onOpenWorkflow(wf.id), "wf-card-title-btn")}
          <span className="workflow-version">v{wf.latest_version}</span>
          <WorkflowVisibilityPill visibility={wf.visibility} />
          {wf.archived && <span className="wf-pill">{U.ico(Archive, 10)} Archived</span>}
        </span>
      ),
    ],
    ["type", "Type", workflowTypeLabel],
    [
      "model",
      "Model",
      (wf) => wf.model_name?.split("/").pop() || U.DASH,
      undefined,
      (wf) => wf.model_name ?? undefined,
    ],
    [
      "launch",
      "Last launch",
      (wf) =>
        wf.launch_count === 0 ? (
          <span className="muted">Never</span>
        ) : (
          <span className="wf-last-launch">
            {wf.last_launched_at && <span>{formatDateTime(wf.last_launched_at)}</span>}
            {wf.latest_workload_state && <LaunchState state={wf.latest_workload_state} />}
          </span>
        ),
      undefined,
      (wf) => U.plural(wf.launch_count, "launch", "launches"),
    ],
    ["owner", "Owner", (wf) => wf.owner],
    ["updated", "Updated", (wf) => formatDateTime(wf.updated_at)],
    [
      "actions",
      <span key="actions" className="sr-only">
        Actions
      </span>,
      (wf) => {
        const menu = menuItems(wf);
        return (
          <span className="wf-row-actions">
            {canSubmit &&
              !wf.archived &&
              U.btn("Launch", () => openLaunch(wf.id), {
                icon: Play,
                dis: busyId === wf.id,
                aria: `Launch ${wf.name}`,
              })}
            {menu.length > 0 && (
              <ActionMenu label={`More actions for ${wf.name}`} items={menu} disabled={busyId === wf.id} />
            )}
          </span>
        );
      },
    ],
  ]);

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
      {justArchived && onPatchWorkflow && (
        <div className="wf-archived-note" role="status">
          <span>Archived {justArchived.name}.</span>
          {U.btn("Undo", () => unarchive(justArchived, onPatchWorkflow), { dis: busyId === justArchived.id })}
        </div>
      )}
      {!empty && (!res.error || res.data || filtered || cursor || f.archived) && (
        <section className="wf-filter-bar" aria-label="Workflow filters">
          {U.segmented("Workflow scope filter", f.scope, (scope) => patch({ scope }), SCOPES, { cls: "scope-tabs" })}
          <div className="wf-filter-inputs">
            {U.searchBox(f.q, (q) => patch({ q }), "Search workflows", "Search workflows, models, or tags")}
            {U.sel("Filter by type", f.mode, (v) => patch({ mode: v as "" | T.EasyDeLWorkflowMode }), TYPES, {
              sr: true,
            })}
            {allTrainers.length > 0 &&
              U.sel(
                "Filter by trainer",
                f.trainer,
                (trainer) => patch({ trainer }),
                [["", "All trainers"], ...allTrainers],
                { sr: true },
              )}
            {allTags.length > 0 &&
              U.sel("Filter by tag", f.tag, (tag) => patch({ tag }), [["", "All tags"], ...allTags], { sr: true })}
            {archived}
            {items.length > 0 && (filtered || f.archived) && U.tb("Clear filters", clearFilters)}
          </div>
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
          {U.tbl(items, columns, (wf) => wf.id, {
            cls: "workflows-table responsive-table",
            wrapCls: "workflows-table-wrap",
            rowTestId: (wf) => `workflow-card-${wf.id}`,
          })}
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
