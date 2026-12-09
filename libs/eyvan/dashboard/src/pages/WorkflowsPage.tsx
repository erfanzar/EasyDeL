// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Archive, Code2, Eye, GitFork, Globe, Lock, Pencil, Play, Plus, Search, Users } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { workloadStatus } from "../api/client";
import { EmptyState } from "../components/EmptyState";
import { ErrorCard } from "../components/ErrorCard";
import { LoadingState } from "../components/PageState";
import { StatusBadge } from "../components/StatusBadge";
import { WorkflowRerunDrawer } from "../components/WorkflowRerunDrawer";
import { formatDateTime } from "../lib/format";
import type {
  AvailableShape,
  EasyDeLWorkflowMode,
  WorkflowDetailResponse,
  WorkflowForkResponse,
  WorkflowLaunchRequest,
  WorkflowLaunchResponse,
  WorkflowListOptions,
  WorkflowListResponse,
  WorkflowRecord,
  WorkflowRevisionResponse,
  WorkflowRevisionSummary,
  WorkflowRevisionsResponse,
  WorkflowVisibility,
} from "../types";

export interface WorkflowsPageProps {
  loadWorkflows: (options: WorkflowListOptions, signal: AbortSignal) => Promise<WorkflowListResponse>;
  loadWorkflowDetail: (workflowId: string, signal?: AbortSignal) => Promise<WorkflowDetailResponse>;
  loadWorkflowRevisions?: (workflowId: string, signal?: AbortSignal) => Promise<WorkflowRevisionsResponse>;
  loadWorkflowRevision?: (
    workflowId: string,
    version: number,
    signal?: AbortSignal,
  ) => Promise<WorkflowRevisionResponse>;
  onForkWorkflow: (workflowId: string) => Promise<WorkflowForkResponse>;
  onLaunchWorkflow: (workflowId: string, input: WorkflowLaunchRequest) => Promise<WorkflowLaunchResponse>;
  loadShapes: () => Promise<AvailableShape[]>;
  onOpenWorkflow: (workflowId: string) => void;
  onCreateWorkflow: () => void;
  onEditWorkflow: (detail: WorkflowDetailResponse) => void;
  onOpenWorkload?: (workloadId: string) => void;
  onNotify?: (message: string) => void;
  canSubmit?: boolean;
  refreshRevision?: number;
}

const MODE_OPTIONS: Array<{ value: "" | EasyDeLWorkflowMode; label: string }> = [
  { value: "", label: "All modes" },
  { value: "sft", label: "SFT" },
  { value: "preference", label: "Preference" },
  { value: "online_rl", label: "Online RL" },
  { value: "agent_flow", label: "AgentFlow" },
  { value: "distillation", label: "Distillation" },
  { value: "reward", label: "Reward / PRM" },
  { value: "eval", label: "Eval" },
  { value: "serve", label: "eSurge Serve" },
  { value: "custom", label: "Custom" },
];

export function WorkflowVisibilityPill({ visibility }: { visibility: WorkflowVisibility }) {
  const Icon = visibility === "private" ? Lock : visibility === "shared" ? Users : Globe;
  return (
    <span className={`wf-pill wf-vis-${visibility}`}>
      <Icon size={11} aria-hidden="true" />
      {visibility}
    </span>
  );
}

export function WorkflowsPage({
  loadWorkflows,
  loadWorkflowDetail,
  loadWorkflowRevisions,
  loadWorkflowRevision,
  onForkWorkflow,
  onLaunchWorkflow,
  loadShapes,
  onOpenWorkflow,
  onCreateWorkflow,
  onEditWorkflow,
  onOpenWorkload,
  onNotify,
  canSubmit = false,
  refreshRevision = 0,
}: WorkflowsPageProps) {
  const [scopeFilter, setScopeFilter] = useState<"all" | "mine" | "shared" | "team">("all");
  const [modeFilter, setModeFilter] = useState<"" | EasyDeLWorkflowMode>("");
  const [trainerFilter, setTrainerFilter] = useState("");
  const [tagFilter, setTagFilter] = useState("");
  const [search, setSearch] = useState("");
  const [includeArchived, setIncludeArchived] = useState(false);

  const [items, setItems] = useState<WorkflowRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const [rerunTarget, setRerunTarget] = useState<WorkflowDetailResponse | null>(null);
  const [rerunRevisions, setRerunRevisions] = useState<WorkflowRevisionSummary[]>([]);
  const [shapes, setShapes] = useState<AvailableShape[]>([]);

  const fetchList = useCallback(
    (signal: AbortSignal) => {
      setLoading(true);
      setError(null);
      loadWorkflows(
        {
          scope: scopeFilter,
          ...(modeFilter ? { mode: modeFilter } : {}),
          ...(trainerFilter ? { trainer_type: trainerFilter } : {}),
          ...(tagFilter ? { tag: tagFilter } : {}),
          ...(search.trim() ? { q: search.trim() } : {}),
          include_archived: includeArchived,
          limit: 100,
        },
        signal,
      )
        .then((res) => {
          if (!signal.aborted) setItems(res.items);
        })
        .catch((err: unknown) => {
          if (!signal.aborted) setError(err instanceof Error ? err.message : "Unable to load workflows");
        })
        .finally(() => {
          if (!signal.aborted) setLoading(false);
        });
    },
    [includeArchived, loadWorkflows, modeFilter, scopeFilter, search, tagFilter, trainerFilter],
  );

  useEffect(() => {
    const controller = new AbortController();
    const timer = globalThis.setTimeout(() => fetchList(controller.signal), search ? 200 : 0);
    return () => {
      globalThis.clearTimeout(timer);
      controller.abort();
    };
  }, [fetchList, refreshRevision, search]);

  const allTags = useMemo(() => {
    const set = new Set<string>();
    for (const wf of items) for (const t of wf.tags) set.add(t);
    return [...set].sort();
  }, [items]);

  const allTrainers = useMemo(() => {
    const set = new Set<string>();
    for (const wf of items) if (wf.trainer_type) set.add(wf.trainer_type);
    return [...set].sort();
  }, [items]);

  const handleOpenRerun = async (workflowId: string) => {
    setBusyId(workflowId);
    try {
      const [detail, availableShapes, revRes] = await Promise.all([
        loadWorkflowDetail(workflowId),
        loadShapes(),
        loadWorkflowRevisions ? loadWorkflowRevisions(workflowId).catch(() => null) : Promise.resolve(null),
      ]);
      setShapes(availableShapes);
      setRerunRevisions(revRes?.revisions ?? []);
      setRerunTarget(detail);
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : "Unable to load workflow for rerun");
    } finally {
      setBusyId(null);
    }
  };

  const rerunWorkflowId = rerunTarget?.workflow.id;
  const loadRevisionForRerun = useMemo(
    () =>
      rerunWorkflowId && loadWorkflowRevision
        ? (version: number, signal?: AbortSignal) => loadWorkflowRevision(rerunWorkflowId, version, signal)
        : undefined,
    [loadWorkflowRevision, rerunWorkflowId],
  );

  const handleOpenEdit = async (workflowId: string) => {
    setBusyId(workflowId);
    try {
      const detail = await loadWorkflowDetail(workflowId);
      onEditWorkflow(detail);
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : "Unable to load workflow editor");
    } finally {
      setBusyId(null);
    }
  };

  const handleFork = async (wf: WorkflowRecord) => {
    setBusyId(wf.id);
    try {
      const forked = await onForkWorkflow(wf.id);
      onNotify?.(`Forked ${wf.name} → ${forked.workflow.name}`);
      onOpenWorkflow(forked.workflow.id);
    } catch (err) {
      onNotify?.(err instanceof Error ? err.message : "Unable to fork workflow");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="page-stack" data-testid="workflows-page">
      <section className="panel inf-topbar">
        <div className="inf-topbar-left">
          <div className="inf-topbar-title">
            <h2>EasyDeL Workflows</h2>
            <span className="inf-topbar-count tabular">
              {items.length} {items.length === 1 ? "workflow" : "workflows"}
            </span>
          </div>
          <div className="inf-topbar-endpoint">
            Reusable visual training, RL, eval, and serving pipelines with custom repos@hash, hooks, and 1-click rerun.
          </div>
        </div>
        {canSubmit && (
          <div className="inf-topbar-actions">
            <button type="button" className="button button-primary" onClick={onCreateWorkflow}>
              <Plus size={13} aria-hidden="true" />
              New EasyDeL Workflow
            </button>
          </div>
        )}
      </section>

      <section className="panel wf-filter-bar" aria-label="Workflow filters">
        <div className="segmented" role="group" aria-label="Workflow scope filter">
          {(
            [
              ["all", "All visible"],
              ["mine", "Mine"],
              ["shared", "Shared with me"],
              ["team", "Team"],
            ] as const
          ).map(([val, label]) => (
            <button
              key={val}
              type="button"
              className={scopeFilter === val ? "segment-active" : ""}
              aria-pressed={scopeFilter === val}
              onClick={() => setScopeFilter(val)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="wf-filter-inputs">
          <label className="search-field">
            <Search size={13} aria-hidden="true" />
            <span className="sr-only">Search workflows</span>
            <input
              type="search"
              placeholder="Search name, model, trainer, tags…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </label>
          <select
            aria-label="Filter by mode"
            value={modeFilter}
            onChange={(e) => setModeFilter(e.target.value as "" | EasyDeLWorkflowMode)}
          >
            {MODE_OPTIONS.map((opt) => (
              <option key={opt.value || "all"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
          <select
            aria-label="Filter by trainer"
            value={trainerFilter}
            onChange={(e) => setTrainerFilter(e.target.value)}
          >
            <option value="">All trainers</option>
            {allTrainers.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
          <label className="wf-inline-check">
            <input type="checkbox" checked={includeArchived} onChange={(e) => setIncludeArchived(e.target.checked)} />
            <span>Archived</span>
          </label>
        </div>

        {allTags.length > 0 && (
          <div className="wf-chip-row">
            {tagFilter && (
              <button type="button" className="wf-pill wf-pill-flow" onClick={() => setTagFilter("")}>
                tag: {tagFilter} ×
              </button>
            )}
            {allTags
              .filter((t) => t !== tagFilter)
              .slice(0, 12)
              .map((t) => (
                <button key={t} type="button" className="wf-pill wf-pill-clickable" onClick={() => setTagFilter(t)}>
                  #{t}
                </button>
              ))}
          </div>
        )}
      </section>

      {error && <ErrorCard error={error} context={{ fallbackTitle: "Unable to load workflows" }} />}

      {loading && items.length === 0 ? (
        <LoadingState label="Loading workflows" />
      ) : items.length === 0 ? (
        <section className="panel data-panel">
          <EmptyState
            title="No EasyDeL workflows match these filters"
            detail={
              canSubmit
                ? "Click New EasyDeL Workflow above to build a visual pipeline with custom Git repos, Python hooks, and one-click reruns."
                : "No workflows are currently visible in this project scope."
            }
          />
        </section>
      ) : (
        <div className="wf-card-grid">
          {items.map((wf) => {
            const busy = busyId === wf.id;
            const modelShort = wf.model_name ? wf.model_name.split("/").slice(-1)[0] : "Model";
            const stageSteps = [
              modelShort,
              wf.trainer_type ? wf.trainer_type.toUpperCase() : wf.mode.toUpperCase(),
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
                    <button type="button" className="wf-card-title-btn" onClick={() => onOpenWorkflow(wf.id)}>
                      {wf.name}
                    </button>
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

                {/* Mini pipeline summary strip */}
                <div className="wf-mini-pipeline" aria-label="Pipeline flow summary">
                  {stageSteps.map((step, i) => (
                    <span key={`${step}-${i}`} className="wf-mini-stage">
                      {i > 0 && <span className="wf-mini-arrow">→</span>}
                      <span className="wf-pill wf-pill-model">{step}</span>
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
                  <span>
                    · {wf.launch_count} launch{wf.launch_count === 1 ? "" : "es"}
                  </span>
                  <span>
                    · {wf.fork_count} fork{wf.fork_count === 1 ? "" : "s"}
                  </span>
                  <span>· updated {formatDateTime(wf.updated_at)}</span>
                </div>

                {wf.forked_from_id && (
                  <div className="wf-card-lineage">
                    <GitFork size={11} aria-hidden="true" />
                    <span>
                      Forked from{" "}
                      <button type="button" className="text-button" onClick={() => onOpenWorkflow(wf.forked_from_id!)}>
                        {wf.forked_from_id}@v{wf.forked_from_version ?? 1}
                      </button>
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
                  {canSubmit && !wf.archived && (
                    <button
                      type="button"
                      className="button button-primary"
                      disabled={busy}
                      onClick={() => void handleOpenRerun(wf.id)}
                    >
                      <Play size={12} aria-hidden="true" />
                      Rerun
                    </button>
                  )}
                  {canSubmit && (
                    <button
                      type="button"
                      className="button button-secondary"
                      disabled={busy}
                      onClick={() => void handleFork(wf)}
                    >
                      <GitFork size={12} aria-hidden="true" />
                      Fork
                    </button>
                  )}
                  {wf.can_manage && (
                    <button
                      type="button"
                      className="button button-secondary"
                      disabled={busy}
                      onClick={() => void handleOpenEdit(wf.id)}
                    >
                      <Pencil size={12} aria-hidden="true" />
                      Edit in Graph
                    </button>
                  )}
                  <button type="button" className="button button-secondary" onClick={() => onOpenWorkflow(wf.id)}>
                    <Eye size={12} aria-hidden="true" />
                    Inspect
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {rerunTarget && (
        <WorkflowRerunDrawer
          open
          workflow={rerunTarget.workflow}
          revision={rerunTarget.latest_revision}
          revisions={rerunRevisions}
          loadRevision={loadRevisionForRerun}
          shapes={shapes}
          onClose={() => {
            setRerunTarget(null);
            setRerunRevisions([]);
          }}
          onLaunch={async (input) => {
            const res = await onLaunchWorkflow(rerunTarget.workflow.id, input);
            onNotify?.(`Launched ${rerunTarget.workflow.name} (v${res.launch.workflow_version})`);
            if (onOpenWorkload && res.launch.workload_id) {
              onOpenWorkload(res.launch.workload_id);
            }
            return res;
          }}
        />
      )}
    </div>
  );
}
