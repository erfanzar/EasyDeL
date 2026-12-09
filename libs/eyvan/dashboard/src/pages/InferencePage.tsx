// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  AlertTriangle,
  ArrowRight,
  Copy,
  Cpu,
  Eye,
  Pencil,
  Play,
  Plus,
  Radio,
  Rocket,
  Search,
  Sparkles,
  Target,
  Wrench,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { workloadStatus } from "../api/client";
import { CopyOnce } from "../components/CopyOnce";
import { EmptyState } from "../components/EmptyState";
import { ErrorCard } from "../components/ErrorCard";
import {
  InferenceDeploymentDrawer,
  type InferenceDeploymentDraftPrefill,
} from "../components/InferenceDeploymentDrawer";
import { MetricCard } from "../components/MetricCard";
import { LoadingState } from "../components/PageState";
import { ProgressBar } from "../components/ProgressBar";
import { StatusBadge } from "../components/StatusBadge";
import { WorkflowRerunDrawer } from "../components/WorkflowRerunDrawer";
import { copyTextToClipboard } from "../lib/clipboard";
import { formatDateTime } from "../lib/format";
import type {
  AvailableShape,
  InferenceDeploymentCreateRequest,
  InferenceDeploymentCreateResponse,
  InferenceDeploymentListItem,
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
  /** Optional managed multi-replica inference fleet callbacks. */
  loadInferenceDeployments?: (signal?: AbortSignal) => Promise<InferenceDeploymentListItem[]>;
  onCreateInferenceDeployment?: (input: InferenceDeploymentCreateRequest) => Promise<InferenceDeploymentCreateResponse>;
  onOpenInferenceDeployment?: (deploymentId: string) => void;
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
  loadInferenceDeployments,
  onCreateInferenceDeployment,
  onOpenInferenceDeployment,
}: InferencePageProps) {
  const [search, setSearch] = useState("");
  const [workflows, setWorkflows] = useState<WorkflowRecord[]>([]);
  const [detailsById, setDetailsById] = useState<Record<string, WorkflowDetailResponse>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const [deployments, setDeployments] = useState<InferenceDeploymentListItem[]>([]);
  const [deploymentsLoading, setDeploymentsLoading] = useState(Boolean(loadInferenceDeployments));
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerPrefill, setDrawerPrefill] = useState<InferenceDeploymentDraftPrefill | null>(null);
  const [createdKeyBanner, setCreatedKeyBanner] = useState<{ slug: string; apiKey: string } | null>(null);
  const [copiedUnified, setCopiedUnified] = useState(false);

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

  const fetchDeployments = useCallback(
    async (signal?: AbortSignal, silent = false) => {
      if (!loadInferenceDeployments) return;
      if (!silent) setDeploymentsLoading(true);
      try {
        const items = await loadInferenceDeployments(signal);
        if (!signal?.aborted) setDeployments(items);
      } catch {
        // Non-fatal: keep page usable if inference fleet table isn't populated yet.
      } finally {
        if (!signal?.aborted && !silent) setDeploymentsLoading(false);
      }
    },
    [loadInferenceDeployments],
  );

  useEffect(() => {
    if (!loadInferenceDeployments) return;
    const ctrl = new AbortController();
    void fetchDeployments(ctrl.signal, false);
    const timer = globalThis.setInterval(() => {
      void fetchDeployments(undefined, true);
    }, 5000);
    return () => {
      ctrl.abort();
      globalThis.clearInterval(timer);
    };
  }, [fetchDeployments, loadInferenceDeployments, refreshRevision]);

  const handleOpenNewFleet = (prefill: InferenceDeploymentDraftPrefill | null = null) => {
    setDrawerPrefill(prefill);
    setDrawerOpen(true);
    void loadShapes()
      .then(setShapes)
      .catch(() => {});
  };

  const handlePromoteWorkflow = async (wf: WorkflowRecord) => {
    setBusyId(wf.id);
    try {
      const detail = detailsById[wf.id] ?? (await loadWorkflowDetail(wf.id));
      const summary = extractServeSummary(detail, wf);
      const rawCfg = asMap(detail.latest_revision.elarge_config);
      const cfg = asMap(rawCfg.config ?? rawCfg.elarge_model ?? rawCfg.elm ?? rawCfg);
      const esurgeObj = asMap(cfg.esurge);
      const esurgeRuntime = asMap(esurgeObj.runtime);
      const maxLen =
        typeof (esurgeRuntime.max_model_len ?? esurgeObj.max_model_len) === "number"
          ? Number(esurgeRuntime.max_model_len ?? esurgeObj.max_model_len)
          : undefined;
      const maxSeqs =
        typeof (esurgeRuntime.max_num_seqs ?? esurgeObj.max_num_seqs) === "number"
          ? Number(esurgeRuntime.max_num_seqs ?? esurgeObj.max_num_seqs)
          : undefined;
      handleOpenNewFleet({
        name: wf.name,
        description: wf.description,
        engine: "esurge",
        model: summary.model ?? wf.model_name ?? "",
        shape: detail.latest_revision.hardware.shape || "v6e-8",
        fleet: detail.latest_revision.hardware.fleet || undefined,
        maxModelLen: maxLen,
        maxNumSeqs: maxSeqs,
        reasoningParser: summary.reasoningParser ?? undefined,
        toolParser: summary.toolParser ?? undefined,
        workflowId: wf.id,
        workflowVersion: detail.latest_revision.version,
        elargeConfig: detail.latest_revision.elarge_config,
        easydelRuntime: detail.latest_revision.runtime,
        environment: detail.latest_revision.environment,
        secretMounts: detail.latest_revision.secret_mounts,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to promote workflow to managed fleet");
    } finally {
      setBusyId(null);
    }
  };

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

  const activeEndpointCount = useMemo(() => {
    const activeManaged = deployments.filter(
      (item) => item.deployment.state === "active" || item.deployment.state === "scaled_to_zero",
    ).length;
    const activeWorkloads = servingWorkloads.filter(
      (w) => w.status === "running" || w.status === "provisioning" || w.status === "queued",
    ).length;
    return activeManaged + activeWorkloads;
  }, [deployments, servingWorkloads]);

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

  const fleetTotals = useMemo(() => {
    let ready = 0;
    let desired = 0;
    let booting = 0;
    let running = 0;
    let waiting = 0;
    let tps = 0;
    const hitVals: number[] = [];
    const ttftVals: number[] = [];
    for (const item of deployments) {
      ready += item.summary.ready_replicas;
      desired += item.deployment.desired_replicas;
      booting += item.summary.warming_replicas + item.summary.provisioning_replicas;
      running += item.summary.total_running_requests;
      waiting += item.summary.total_waiting_requests;
      tps += item.summary.total_tokens_per_second;
      if (item.summary.mean_prefix_hit_rate != null) hitVals.push(item.summary.mean_prefix_hit_rate);
      if (item.summary.mean_ttft_ms != null) ttftVals.push(item.summary.mean_ttft_ms);
    }
    return {
      ready,
      desired,
      booting,
      running,
      waiting,
      tps,
      meanHit: hitVals.length > 0 ? hitVals.reduce((a, b) => a + b, 0) / hitVals.length : null,
      meanTtft: ttftVals.length > 0 ? ttftVals.reduce((a, b) => a + b, 0) / ttftVals.length : null,
    };
  }, [deployments]);

  const unifiedBaseUrl =
    (typeof window !== "undefined" ? window.location.origin : "http://localhost:8080") + "/inference/v1";

  return (
    <div className="page-stack">
      {/* Compact Operations Header Bar — no eyebrow, no filler prose */}
      <section className="panel inf-topbar">
        <div className="inf-topbar-left">
          <div className="inf-topbar-title">
            <h2>Inference</h2>
            <span className="inf-topbar-count tabular">
              {activeEndpointCount} active · {workflows.length} serve{" "}
              {workflows.length === 1 ? "workflow" : "workflows"}
            </span>
          </div>
          {loadInferenceDeployments && (
            <div className="inf-topbar-endpoint">
              <span className="inf-topbar-label">Unified Router</span>
              <code className="monospace">{unifiedBaseUrl}</code>
              <button
                type="button"
                className="text-button"
                onClick={() => {
                  void copyTextToClipboard(unifiedBaseUrl).then((ok) => {
                    if (ok) {
                      setCopiedUnified(true);
                      onNotify?.("Copied unified /inference/v1 endpoint URL");
                    }
                  });
                }}
              >
                <Copy size={11} aria-hidden="true" /> {copiedUnified ? "Copied" : "Copy /inference/v1"}
              </button>
            </div>
          )}
        </div>

        <div className="inf-topbar-actions">
          {canSubmit && onCreateInferenceDeployment && (
            <button type="button" className="button button-primary" onClick={() => handleOpenNewFleet(null)}>
              <Rocket size={13} aria-hidden="true" />
              New Managed Fleet
            </button>
          )}
          {canSubmit && (
            <button
              type="button"
              className={`button ${onCreateInferenceDeployment ? "button-secondary" : "button-primary"}`}
              onClick={onCreateServeWorkflow}
            >
              <Plus size={13} aria-hidden="true" />
              New eSurge Endpoint
            </button>
          )}
          <button type="button" className="button button-secondary" onClick={() => onAttachEvals({})}>
            <Target size={13} aria-hidden="true" />
            Open Eval Studio
          </button>
        </div>
      </section>

      {createdKeyBanner && (
        <CopyOnce label={`Shared API Key for ${createdKeyBanner.slug}`} value={createdKeyBanner.apiKey} />
      )}

      {error && <ErrorCard error={error} context={{ fallbackTitle: "Unable to load inference state" }} />}

      {/* Fleet-Wide KPI Summary Strip */}
      {loadInferenceDeployments && deployments.length > 0 && (
        <section className="metric-grid metric-grid-four" aria-label="Inference fleet overview">
          <MetricCard
            label="Ready Replicas"
            value={`${fleetTotals.ready} / ${fleetTotals.desired}`}
            delta={fleetTotals.booting > 0 ? `${fleetTotals.booting} booting` : "converged"}
            deltaTone={fleetTotals.booting > 0 ? "warning" : "positive"}
            detail={`${deployments.length} managed ${deployments.length === 1 ? "fleet" : "fleets"} active`}
            tone={fleetTotals.ready > 0 ? "positive" : "warning"}
          />
          <MetricCard
            label="Throughput"
            value={`${fleetTotals.tps.toFixed(1)} tok/s`}
            detail="live aggregate across ready replicas"
            tone="accent"
          />
          <MetricCard
            label="Prefix Cache Hit"
            value={fleetTotals.meanHit != null ? `${Math.round(fleetTotals.meanHit * 100)}%` : "—"}
            delta={fleetTotals.meanTtft != null ? `TTFT ${Math.round(fleetTotals.meanTtft)} ms` : undefined}
            deltaTone="neutral"
            detail="prefix-aware router + engine cache"
            tone={fleetTotals.meanHit != null && fleetTotals.meanHit >= 0.5 ? "positive" : "neutral"}
          />
          <MetricCard
            label="In-Flight"
            value={`${fleetTotals.running} / ${fleetTotals.waiting}`}
            detail="running / queued requests"
            tone={fleetTotals.waiting > 0 ? "warning" : "neutral"}
          />
        </section>
      )}

      {/* Managed Spot-Resilient Inference Fleets — zero-overflow architectural fleet cards */}
      {loadInferenceDeployments && (
        <section className="panel data-panel" data-testid="managed-inference-section">
          <div className="panel-header">
            <div>
              <h2>Managed Inference Fleets</h2>
              <p>Spot-resilient multi-replica fleets behind prefix-aware /inference/v1 routing</p>
            </div>
          </div>

          {deploymentsLoading && deployments.length === 0 ? (
            <LoadingState label="Loading managed inference fleets" />
          ) : deployments.length === 0 ? (
            <EmptyState
              title="No managed inference fleets yet"
              detail={
                canSubmit
                  ? "Deploy a Spot-resilient multi-replica fleet (e.g. 6–8 × v6e-8) with proactive preemption replacement and one shared API key."
                  : "Ask a project submitter to deploy a managed inference fleet."
              }
            />
          ) : (
            <div className="inf-fleet-list">
              {deployments.map((item) => {
                const dep = item.deployment;
                const sum = item.summary;
                const rawCfg = asMap(dep.engine_spec.elarge_config);
                const innerCfg = asMap(rawCfg.config ?? rawCfg.elarge_model ?? rawCfg.elm ?? rawCfg);
                const shardingObj = asMap(innerCfg.sharding);
                const axisDims = Array.isArray(shardingObj.axis_dims) ? shardingObj.axis_dims : null;
                const tpDim = axisDims && axisDims.length >= 5 ? axisDims[4] : null;
                const readyPct =
                  dep.desired_replicas > 0
                    ? Math.min(100, Math.round((sum.ready_replicas / dep.desired_replicas) * 100))
                    : 0;
                const tone =
                  dep.state === "active"
                    ? "running"
                    : dep.state === "paused" || dep.state === "scaled_to_zero"
                      ? "queued"
                      : "cancelled";

                const specParts: string[] = [
                  dep.engine_spec.served_model_name || dep.engine_spec.model,
                  dep.engine_spec.engine,
                ];
                if (dep.engine_spec.max_model_len != null) {
                  specParts.push(`${formatContextLength(dep.engine_spec.max_model_len)} ctx`);
                }
                if (tpDim != null) specParts.push(`tp=${String(tpDim)}`);
                if (dep.engine_spec.reasoning_parser || dep.engine_spec.tool_parser) {
                  specParts.push(
                    [dep.engine_spec.reasoning_parser, dep.engine_spec.tool_parser].filter(Boolean).join(" / "),
                  );
                }
                specParts.push(
                  `${dep.capacity_policy.shape} ${dep.capacity_policy.capacity_class}${dep.capacity_policy.spot_strict ? " strict" : ""}`,
                );
                if (dep.capacity_policy.zones.length > 0) {
                  specParts.push(dep.capacity_policy.zones.join(", "));
                }

                const bootingParts: string[] = [
                  `min ${dep.autoscale_policy.min_replicas}`,
                  `max ${dep.autoscale_policy.max_replicas}`,
                ];
                if (sum.warming_replicas > 0) bootingParts.push(`${sum.warming_replicas} warm`);
                if (sum.provisioning_replicas > 0) bootingParts.push(`${sum.provisioning_replicas} prov`);

                return (
                  <article key={dep.id} className="inf-fleet-row" data-testid={`managed-deployment-${dep.id}`}>
                    <div className="inf-fleet-row-head">
                      <div className="inf-fleet-identity">
                        <button
                          type="button"
                          className="text-button inf-fleet-title"
                          onClick={() => onOpenInferenceDeployment?.(dep.id)}
                        >
                          {dep.name}
                        </button>
                        <StatusBadge value={dep.state} tone={tone} />
                        <span className="inf-fleet-scope">
                          {dep.org_id}/{dep.project_id}
                        </span>
                        {(sum.preemption_warn_replicas > 0 || sum.draining_replicas > 0) && (
                          <span className="inf-warn-cell">
                            <AlertTriangle size={11} aria-hidden="true" />
                            {sum.preemption_warn_replicas} warn · {sum.draining_replicas} drain
                          </span>
                        )}
                      </div>

                      <div className="inf-fleet-actions">
                        <span className="inf-fleet-key monospace" title="Shared deployment API key prefix">
                          {dep.api_key_prefix}
                        </span>
                        <button
                          type="button"
                          className="button button-secondary"
                          onClick={() => onOpenInferenceDeployment?.(dep.id)}
                        >
                          Manage
                          <ArrowRight size={12} aria-hidden="true" />
                        </button>
                      </div>
                    </div>

                    <div className="inf-fleet-specs monospace">
                      {specParts.map((part, idx) => (
                        <span key={`${dep.id}-spec-${idx}`} className="inf-spec-token">
                          {idx > 0 && (
                            <span className="inf-spec-sep" aria-hidden="true">
                              ·
                            </span>
                          )}
                          <span>{part}</span>
                        </span>
                      ))}
                    </div>

                    <div className="inf-fleet-metrics tabular">
                      <div className="inf-fleet-metric inf-fleet-metric-replicas">
                        <div className="inf-fleet-metric-top">
                          <span className="inf-fleet-metric-label">Replicas</span>
                          <strong className="inf-fleet-metric-val">
                            {sum.ready_replicas} / {dep.desired_replicas} ready
                          </strong>
                        </div>
                        <ProgressBar
                          value={readyPct}
                          label={`${dep.name} replica readiness`}
                          tone={sum.ready_replicas >= dep.desired_replicas ? "green" : "accent"}
                        />
                        <span className="inf-fleet-metric-sub">{bootingParts.join(" · ")}</span>
                      </div>

                      <div className="inf-fleet-metric">
                        <span className="inf-fleet-metric-label">Throughput</span>
                        <strong className="inf-fleet-metric-val">{sum.total_tokens_per_second.toFixed(1)} tok/s</strong>
                        <span className="inf-fleet-metric-sub">
                          TTFT {sum.mean_ttft_ms != null ? `${Math.round(sum.mean_ttft_ms)} ms` : "—"}
                        </span>
                      </div>

                      <div className="inf-fleet-metric">
                        <span className="inf-fleet-metric-label">Cache</span>
                        <strong className="inf-fleet-metric-val">
                          {sum.mean_prefix_hit_rate != null
                            ? `${Math.round(sum.mean_prefix_hit_rate * 100)}% hit`
                            : "—"}
                        </strong>
                        <span className="inf-fleet-metric-sub">
                          KV {sum.mean_kv_utilization != null ? `${Math.round(sum.mean_kv_utilization * 100)}%` : "—"}
                        </span>
                      </div>

                      <div className="inf-fleet-metric">
                        <span className="inf-fleet-metric-label">In-Flight</span>
                        <strong className="inf-fleet-metric-val">
                          {sum.total_running_requests} / {sum.total_waiting_requests}
                        </strong>
                        <span className="inf-fleet-metric-sub">running / queued</span>
                      </div>

                      <div className="inf-fleet-metric inf-fleet-metric-route">
                        <span className="inf-fleet-metric-label">Endpoint</span>
                        <strong className="inf-fleet-metric-val inf-truncate" title={item.deployment_endpoint_path}>
                          {item.deployment_endpoint_path}
                        </strong>
                        <span className="inf-fleet-metric-sub">rev {dep.revision}</span>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </section>
      )}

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

      {/* Saved Inference (serve) Workflows — compact bar when empty so live fleets own the viewport */}
      <section className="panel data-panel">
        <div className="panel-header">
          <div>
            <h2>Saved eSurge Serve Workflows</h2>
            <p>Reusable eLarge serving templates with sharding, context length, and parsers</p>
          </div>
          {workflows.length > 0 && (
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
          )}
        </div>

        {loading && workflows.length === 0 ? (
          <LoadingState label="Loading inference workflows" />
        ) : filteredWorkflows.length === 0 ? (
          <div className="inf-quiet-empty">
            <span>
              {workflows.length === 0
                ? "No saved serve workflows in this project scope."
                : "No inference workflows match your search."}
            </span>
            {canSubmit && workflows.length === 0 && (
              <button type="button" className="text-button" onClick={onCreateServeWorkflow}>
                <Plus size={12} aria-hidden="true" /> Create serve workflow in Studio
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
                    {canSubmit && onCreateInferenceDeployment && (
                      <button
                        type="button"
                        className="button button-secondary button-small"
                        disabled={busy}
                        onClick={() => void handlePromoteWorkflow(wf)}
                      >
                        <Rocket size={12} aria-hidden="true" />
                        Promote to Fleet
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
      {onCreateInferenceDeployment && (
        <InferenceDeploymentDrawer
          open={drawerOpen}
          prefill={drawerPrefill}
          shapes={shapes}
          onClose={() => {
            setDrawerOpen(false);
            setDrawerPrefill(null);
          }}
          onCreate={async (input) => {
            const res = await onCreateInferenceDeployment(input);
            if (res.api_key) {
              setCreatedKeyBanner({ slug: res.deployment.slug, apiKey: res.api_key });
            }
            onNotify?.(`Deployed managed inference fleet ${res.deployment.slug}`);
            await fetchDeployments();
          }}
        />
      )}
    </div>
  );
}
