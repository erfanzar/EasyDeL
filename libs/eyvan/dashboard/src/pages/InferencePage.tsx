// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  ArrowRight,
  Cpu,
  Eye,
  Pencil,
  Play,
  Plus,
  Radio,
  Search,
  Server,
  Sparkles,
  Target,
  Wrench,
} from "lucide-react";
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
  WorkflowDetailResponse,
  WorkflowLaunchRequest,
  WorkflowLaunchResponse,
  WorkflowListOptions,
  WorkflowListResponse,
  WorkflowRecord,
  WorkflowRevisionResponse,
  WorkflowRevisionSummary,
  WorkflowRevisionsResponse,
  WorkloadSummary,
} from "../types";
import { WorkflowVisibilityPill } from "./WorkflowsPage";

export interface AttachEvalsTarget {
  inferenceWorkflowId?: string;
  endpointUrl?: string;
  servedModel?: string;
}

export interface InferencePageProps {
  workloads: WorkloadSummary[];
  loadWorkflows: (options: WorkflowListOptions, signal: AbortSignal) => Promise<WorkflowListResponse>;
  loadWorkflowDetail: (workflowId: string, signal?: AbortSignal) => Promise<WorkflowDetailResponse>;
  loadWorkflowRevisions?: (workflowId: string, signal?: AbortSignal) => Promise<WorkflowRevisionsResponse>;
  loadWorkflowRevision?: (
    workflowId: string,
    version: number,
    signal?: AbortSignal,
  ) => Promise<WorkflowRevisionResponse>;
  onLaunchWorkflow: (workflowId: string, input: WorkflowLaunchRequest) => Promise<WorkflowLaunchResponse>;
  loadShapes: () => Promise<AvailableShape[]>;
  onCreateServeWorkflow: () => void;
  onEditWorkflow: (detail: WorkflowDetailResponse) => void;
  onOpenWorkflow: (workflowId: string) => void;
  onOpenWorkload: (workloadId: string) => void;
  onAttachEvals: (target: AttachEvalsTarget) => void;
  onNotify?: (message: string) => void;
  canSubmit?: boolean;
  refreshRevision?: number;
}

interface ServeConfigSummary {
  model: string | null;
  dpTpLabel: string | null;
  maxModelLenLabel: string | null;
  toolParser: string | null;
  reasoningParser: string | null;
  hardwareLabel: string | null;
}

function asMap(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

function formatContextLength(tokens: number): string {
  if (tokens >= 1024 && tokens % 1024 === 0) return `${tokens / 1024}K`;
  if (tokens >= 1000) return `${Math.round(tokens / 1000)}K`;
  return String(tokens);
}

export function extractServeSummary(
  detail: WorkflowDetailResponse | undefined,
  wf: WorkflowRecord,
): ServeConfigSummary {
  if (!detail) {
    return {
      model: wf.model_name ?? null,
      dpTpLabel: null,
      maxModelLenLabel: null,
      toolParser: null,
      reasoningParser: null,
      hardwareLabel: null,
    };
  }
  const rawCfg = asMap(detail.latest_revision.elarge_config);
  const cfg = asMap(rawCfg.config ?? rawCfg.elarge_model ?? rawCfg.elm ?? rawCfg);
  const modelObj = asMap(cfg.model);
  const model = (typeof modelObj.name_or_path === "string" && modelObj.name_or_path.trim()) || wf.model_name || null;

  const shardingObj = asMap(cfg.sharding);
  const axisDims = Array.isArray(shardingObj.axis_dims) ? shardingObj.axis_dims : null;
  let dpTpLabel: string | null = null;
  if (axisDims && axisDims.length >= 5) {
    const dp = axisDims[1];
    const fsdp = axisDims[2];
    const tp = axisDims[4];
    const parts: string[] = [];
    if (dp !== undefined) parts.push(`dp=${dp}`);
    if (tp !== undefined) parts.push(`tp=${tp}`);
    if (fsdp !== undefined && fsdp !== 1) parts.push(`fsdp=${fsdp}`);
    dpTpLabel = parts.join(" · ");
  }

  const esurgeObj = asMap(cfg.esurge);
  const esurgeRuntime = asMap(esurgeObj.runtime);
  const esurgeParsing = asMap(esurgeObj.parsing);
  const rawMaxLen = esurgeRuntime.max_model_len ?? esurgeObj.max_model_len;
  const maxModelLenLabel =
    typeof rawMaxLen === "number" && Number.isFinite(rawMaxLen) && rawMaxLen > 0
      ? formatContextLength(rawMaxLen)
      : null;

  const toolParser =
    typeof esurgeParsing.tool_parser === "string" && esurgeParsing.tool_parser.trim()
      ? esurgeParsing.tool_parser.trim()
      : typeof esurgeObj.tool_parser === "string" && esurgeObj.tool_parser.trim()
        ? esurgeObj.tool_parser.trim()
        : null;
  const reasoningParser =
    typeof esurgeParsing.reasoning_parser === "string" && esurgeParsing.reasoning_parser.trim()
      ? esurgeParsing.reasoning_parser.trim()
      : typeof esurgeObj.reasoning_parser === "string" && esurgeObj.reasoning_parser.trim()
        ? esurgeObj.reasoning_parser.trim()
        : null;

  const hw = detail.latest_revision.hardware;
  const hardwareLabel =
    hw.fleet && hw.shape
      ? `${hw.fleet}/${hw.shape}${hw.pods > 1 ? ` × ${hw.pods}` : ""}`
      : hw.shape
        ? `${hw.shape}${hw.pods > 1 ? ` × ${hw.pods}` : ""}`
        : null;

  return {
    model,
    dpTpLabel,
    maxModelLenLabel,
    toolParser,
    reasoningParser,
    hardwareLabel,
  };
}

export function InferencePage({
  workloads,
  loadWorkflows,
  loadWorkflowDetail,
  loadWorkflowRevisions,
  loadWorkflowRevision,
  onLaunchWorkflow,
  loadShapes,
  onCreateServeWorkflow,
  onEditWorkflow,
  onOpenWorkflow,
  onOpenWorkload,
  onAttachEvals,
  onNotify,
  canSubmit = false,
  refreshRevision = 0,
}: InferencePageProps) {
  const [search, setSearch] = useState("");
  const [workflows, setWorkflows] = useState<WorkflowRecord[]>([]);
  const [detailsById, setDetailsById] = useState<Record<string, WorkflowDetailResponse>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const [rerunTarget, setRerunTarget] = useState<WorkflowDetailResponse | null>(null);
  const [rerunRevisions, setRerunRevisions] = useState<WorkflowRevisionSummary[]>([]);
  const [shapes, setShapes] = useState<AvailableShape[]>([]);

  const fetchServeWorkflows = useCallback(
    (signal: AbortSignal) => {
      setLoading(true);
      setError(null);
      loadWorkflows({ mode: "serve", limit: 100 }, signal)
        .then(async (res) => {
          if (signal.aborted) return;
          setWorkflows(res.items);
          const detailResults = await Promise.allSettled(
            res.items.slice(0, 24).map((wf) => loadWorkflowDetail(wf.id, signal)),
          );
          if (signal.aborted) return;
          const nextMap: Record<string, WorkflowDetailResponse> = {};
          for (const settled of detailResults) {
            if (settled.status === "fulfilled") {
              nextMap[settled.value.workflow.id] = settled.value;
            }
          }
          setDetailsById(nextMap);
        })
        .catch((err: unknown) => {
          if (!signal.aborted) setError(err instanceof Error ? err.message : "Unable to load inference workflows");
        })
        .finally(() => {
          if (!signal.aborted) setLoading(false);
        });
    },
    [loadWorkflowDetail, loadWorkflows],
  );

  useEffect(() => {
    const controller = new AbortController();
    fetchServeWorkflows(controller.signal);
    return () => controller.abort();
  }, [fetchServeWorkflows, refreshRevision]);

  const serveWorkflowIds = useMemo(() => new Set(workflows.map((wf) => wf.id)), [workflows]);
  const workflowsById = useMemo(() => new Map(workflows.map((wf) => [wf.id, wf])), [workflows]);

  const servingWorkloads = useMemo(() => {
    const list = workloads.filter((w) => {
      const mode = w.labels?.["eyvan.workflow_mode"];
      const wfId = w.labels?.["eyvan.workflow_id"];
      return mode === "serve" || Boolean(w.serviceEndpoint) || (wfId !== undefined && serveWorkflowIds.has(wfId));
    });
    const activeOrder = new Set(["running", "provisioning", "planning", "queued"]);
    return [...list].sort((a, b) => {
      const aActive = activeOrder.has(a.status) ? 0 : 1;
      const bActive = activeOrder.has(b.status) ? 0 : 1;
      if (aActive !== bActive) return aActive - bActive;
      return b.submittedAt.localeCompare(a.submittedAt);
    });
  }, [serveWorkflowIds, workloads]);

  const activeEndpointCount = useMemo(
    () =>
      servingWorkloads.filter((w) => w.status === "running" || w.status === "provisioning" || w.status === "queued")
        .length,
    [servingWorkloads],
  );

  const filteredWorkflows = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return workflows;
    return workflows.filter((wf) => {
      const summary = extractServeSummary(detailsById[wf.id], wf);
      const hay = [
        wf.name,
        wf.description,
        summary.model ?? "",
        summary.toolParser ?? "",
        summary.reasoningParser ?? "",
        summary.hardwareLabel ?? "",
        ...wf.tags,
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  }, [detailsById, search, workflows]);

  const handleOpenLaunch = async (workflowId: string) => {
    setBusyId(workflowId);
    try {
      const existingDetail = detailsById[workflowId];
      const [detail, loadedShapes, revisionsResp] = await Promise.all([
        existingDetail ? Promise.resolve(existingDetail) : loadWorkflowDetail(workflowId),
        loadShapes().catch(() => [] as AvailableShape[]),
        loadWorkflowRevisions ? loadWorkflowRevisions(workflowId).catch(() => null) : Promise.resolve(null),
      ]);
      setShapes(loadedShapes);
      setRerunRevisions(revisionsResp?.revisions ?? []);
      setRerunTarget(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load inference workflow for launch");
    } finally {
      setBusyId(null);
    }
  };

  const handleEdit = async (workflowId: string) => {
    setBusyId(workflowId);
    try {
      const detail = detailsById[workflowId] ?? (await loadWorkflowDetail(workflowId));
      onEditWorkflow(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to open inference workflow editor");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="page-stack">
      <section className="panel inf-hero">
        <div className="inf-hero-copy">
          <div className="inf-hero-eyebrow">
            <Radio size={13} aria-hidden="true" />
            <span>Standalone eSurge Serving</span>
          </div>
          <h2>Inference Endpoints &amp; Serve Workflows</h2>
          <p>
            Launch saved EasyDeL <strong>eSurge</strong> serving deployments in one click, monitor live endpoints, or
            attach official benchmarks straight from any serving setup.
          </p>
          <div className="wf-chip-row">
            <span className="wf-pill wf-pill-model">
              <Server size={11} aria-hidden="true" />
              {workflows.length} saved serve {workflows.length === 1 ? "workflow" : "workflows"}
            </span>
            <span className={`wf-pill${activeEndpointCount > 0 ? " wf-pill-hook" : ""}`}>
              <Radio size={11} aria-hidden="true" />
              {activeEndpointCount} active {activeEndpointCount === 1 ? "deployment" : "deployments"}
            </span>
          </div>
        </div>

        <div className="inf-hero-actions">
          {canSubmit && (
            <button type="button" className="button button-primary" onClick={onCreateServeWorkflow}>
              <Plus size={14} aria-hidden="true" />
              New eSurge Endpoint
            </button>
          )}
          <button type="button" className="button button-secondary" onClick={() => onAttachEvals({})}>
            <Target size={14} aria-hidden="true" />
            Open Eval Studio
            <ArrowRight size={13} aria-hidden="true" />
          </button>
        </div>
      </section>

      {error && <ErrorCard error={error} context={{ fallbackTitle: "Unable to load inference state" }} />}

      {/* Active & Recent Serving Workloads */}
      {servingWorkloads.length > 0 && (
        <section className="panel inf-section">
          <div className="inf-section-head">
            <div>
              <h3>Active &amp; Recent Serving Workloads</h3>
              <p>Live eSurge deployments in this project scope. Attach benchmarks directly to a running endpoint.</p>
            </div>
            <span className="wf-pill">{servingWorkloads.length} workloads</span>
          </div>

          <div className="inf-endpoint-grid">
            {servingWorkloads.slice(0, 8).map((wl) => {
              const linkedWfId = wl.labels?.["eyvan.workflow_id"];
              const linkedWf = linkedWfId ? workflowsById.get(linkedWfId) : undefined;
              const accel = wl.resources.accelerator
                ? `${wl.resources.accelerator}${wl.resources.slices && wl.resources.slices > 1 ? ` × ${wl.resources.slices}` : ""}`
                : `${wl.resources.cpu} CPU`;
              return (
                <article key={wl.id} className="inf-endpoint-card" data-testid={`serving-workload-${wl.id}`}>
                  <div className="wf-card-top">
                    <div className="wf-card-title-group">
                      <button type="button" className="wf-card-title-btn" onClick={() => onOpenWorkload(wl.id)}>
                        {wl.name}
                      </button>
                      <StatusBadge value={wl.status} tone={wl.status} chip />
                    </div>
                    <span className="wf-pill">{accel}</span>
                  </div>

                  {wl.serviceEndpoint ? (
                    <div className="inf-endpoint-url mono" title={wl.serviceEndpoint}>
                      <Radio size={11} aria-hidden="true" />
                      <span>{wl.serviceEndpoint}</span>
                    </div>
                  ) : (
                    <div className="inf-endpoint-meta">
                      <span>Submitted {formatDateTime(wl.submittedAt)}</span>
                      {linkedWf && <span>· {linkedWf.name}</span>}
                    </div>
                  )}

                  <div className="wf-card-actions">
                    <button
                      type="button"
                      className="button button-primary button-small"
                      onClick={() =>
                        wl.serviceEndpoint
                          ? onAttachEvals({
                              endpointUrl: wl.serviceEndpoint,
                              servedModel: linkedWf?.model_name ?? wl.name,
                            })
                          : onAttachEvals(linkedWfId ? { inferenceWorkflowId: linkedWfId } : {})
                      }
                    >
                      <Target size={12} aria-hidden="true" />
                      Attach Evals
                      <ArrowRight size={12} aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      className="button button-secondary button-small"
                      onClick={() => onOpenWorkload(wl.id)}
                    >
                      <Eye size={12} aria-hidden="true" />
                      Workload
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}

      {/* Saved Inference (serve) Workflows */}
      <section className="panel inf-section">
        <div className="inf-section-head">
          <div>
            <h3>Saved eSurge Serve Workflows</h3>
            <p>Reusable inference configurations with sharding, context length, and tool/reasoning parsers.</p>
          </div>
          <label className="search-field">
            <Search size={13} aria-hidden="true" />
            <span className="sr-only">Search inference workflows</span>
            <input
              type="search"
              placeholder="Search model, name, parser…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </label>
        </div>

        {loading && workflows.length === 0 ? (
          <LoadingState label="Loading inference workflows" />
        ) : filteredWorkflows.length === 0 ? (
          <div className="wf-empty-wrap">
            <EmptyState
              title={
                workflows.length === 0
                  ? "No saved eSurge inference workflows yet"
                  : "No inference workflows match your search"
              }
              detail={
                canSubmit
                  ? "Create a standalone eSurge serving workflow in EasyDeL Studio to launch endpoints in 1 click and attach benchmarks."
                  : "Ask a project submitter to save an eSurge serve workflow in this project."
              }
            />
            {canSubmit && (
              <button type="button" className="button button-primary" onClick={onCreateServeWorkflow}>
                <Plus size={14} aria-hidden="true" />
                New eSurge Endpoint
              </button>
            )}
          </div>
        ) : (
          <div className="wf-card-grid">
            {filteredWorkflows.map((wf) => {
              const summary = extractServeSummary(detailsById[wf.id], wf);
              const busy = busyId === wf.id;
              return (
                <article key={wf.id} className="panel wf-card inf-serve-card" data-testid={`inference-card-${wf.id}`}>
                  <div className="wf-card-top">
                    <div className="wf-card-title-group">
                      <button type="button" className="wf-card-title-btn" onClick={() => onOpenWorkflow(wf.id)}>
                        {wf.name}
                      </button>
                      <span className="wf-pill wf-pill-flow">v{wf.latest_version}</span>
                      <WorkflowVisibilityPill visibility={wf.visibility} />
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

                  <div className="inf-spec-strip">
                    {summary.model && (
                      <span className="wf-pill wf-pill-model" title={`Model: ${summary.model}`}>
                        <Sparkles size={11} aria-hidden="true" />
                        {summary.model}
                      </span>
                    )}
                    {summary.dpTpLabel && (
                      <span className="wf-pill" title="Sharding axes">
                        {summary.dpTpLabel}
                      </span>
                    )}
                    {summary.maxModelLenLabel && (
                      <span className="wf-pill wf-pill-flow" title="Max context length">
                        {summary.maxModelLenLabel} ctx
                      </span>
                    )}
                    {summary.toolParser && (
                      <span className="wf-pill wf-pill-code" title="Tool parser">
                        <Wrench size={10} aria-hidden="true" />
                        {summary.toolParser}
                      </span>
                    )}
                    {summary.reasoningParser && (
                      <span className="wf-pill wf-pill-hook" title="Reasoning parser">
                        think: {summary.reasoningParser}
                      </span>
                    )}
                    {summary.hardwareLabel && (
                      <span className="wf-pill" title="Hardware template">
                        <Cpu size={10} aria-hidden="true" />
                        {summary.hardwareLabel}
                      </span>
                    )}
                  </div>

                  <div className="wf-card-meta">
                    <span>
                      by <strong>{wf.owner}</strong>
                    </span>
                    <span>·</span>
                    <span>
                      {wf.launch_count} {wf.launch_count === 1 ? "launch" : "launches"}
                    </span>
                    <span>·</span>
                    <span>Updated {formatDateTime(wf.updated_at)}</span>
                  </div>

                  <div className="wf-card-actions">
                    {canSubmit && (
                      <button
                        type="button"
                        className="button button-primary button-small"
                        disabled={busy}
                        onClick={() => void handleOpenLaunch(wf.id)}
                      >
                        <Play size={12} aria-hidden="true" />
                        Launch Server
                      </button>
                    )}
                    <button
                      type="button"
                      className="button button-secondary button-small inf-attach-eval-btn"
                      onClick={() => onAttachEvals({ inferenceWorkflowId: wf.id })}
                    >
                      <Target size={12} aria-hidden="true" />
                      Attach Evals
                      <ArrowRight size={12} aria-hidden="true" />
                    </button>
                    {wf.can_manage && (
                      <button
                        type="button"
                        className="button button-secondary button-small"
                        disabled={busy}
                        onClick={() => void handleEdit(wf.id)}
                      >
                        <Pencil size={12} aria-hidden="true" />
                        Edit
                      </button>
                    )}
                    <button
                      type="button"
                      className="button button-secondary button-small"
                      onClick={() => onOpenWorkflow(wf.id)}
                    >
                      <Eye size={12} aria-hidden="true" />
                      Inspect
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {rerunTarget && (
        <WorkflowRerunDrawer
          open
          workflow={rerunTarget.workflow}
          revision={rerunTarget.latest_revision}
          revisions={rerunRevisions}
          loadRevision={
            loadWorkflowRevision
              ? (version, signal) => loadWorkflowRevision(rerunTarget.workflow.id, version, signal)
              : undefined
          }
          shapes={shapes}
          onClose={() => {
            setRerunTarget(null);
            setRerunRevisions([]);
          }}
          onLaunch={async (input) => {
            const res = await onLaunchWorkflow(rerunTarget.workflow.id, input);
            onNotify?.(`Launched eSurge server ${res.launch.workload_id}`);
            if (res.launch.workload_id) onOpenWorkload(res.launch.workload_id);
            return res;
          }}
        />
      )}
    </div>
  );
}
