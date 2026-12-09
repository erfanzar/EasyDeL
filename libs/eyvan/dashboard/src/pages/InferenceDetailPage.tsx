// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  AlertTriangle,
  ArrowLeft,
  Copy,
  Eye,
  KeyRound,
  Pause,
  Pencil,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Terminal,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { ConfirmDialog } from "../components/ConfirmDialog";
import { CopyOnce } from "../components/CopyOnce";
import { serializeYaml } from "../components/easydel/yamlSync";
import { EmptyState } from "../components/EmptyState";
import { ErrorCard } from "../components/ErrorCard";
import { InferenceDeploymentDrawer } from "../components/InferenceDeploymentDrawer";
import { InferencePlaygroundDrawer } from "../components/InferencePlaygroundDrawer";
import { MetricCard } from "../components/MetricCard";
import { LoadingState } from "../components/PageState";
import { StatusBadge } from "../components/StatusBadge";
import { copyTextToClipboard } from "../lib/clipboard";
import { formatDateTime } from "../lib/format";
import type {
  AvailableShape,
  InferenceApiKeyResponse,
  InferenceDeploymentDetailResponse,
  InferenceDeploymentRecord,
  InferenceDeploymentScaleRequest,
  InferenceDeploymentUpdateRequest,
  InferenceReplicaRecord,
  InferenceReplicaState,
  InferenceTelemetryPoint,
  WorkloadStatus,
} from "../types";

export interface InferenceDetailPageProps {
  deploymentId: string;
  loadDetail: (deploymentId: string, signal?: AbortSignal) => Promise<InferenceDeploymentDetailResponse>;
  loadShapes: () => Promise<AvailableShape[]>;
  onUpdate: (deploymentId: string, patch: InferenceDeploymentUpdateRequest) => Promise<InferenceDeploymentRecord>;
  onScale: (deploymentId: string, input: InferenceDeploymentScaleRequest) => Promise<InferenceDeploymentRecord>;
  onPause: (deploymentId: string) => Promise<InferenceDeploymentRecord>;
  onResume: (deploymentId: string) => Promise<InferenceDeploymentRecord>;
  onDelete: (deploymentId: string) => Promise<void>;
  onRevealKey: (deploymentId: string) => Promise<InferenceApiKeyResponse>;
  onRotateKey: (deploymentId: string) => Promise<InferenceApiKeyResponse>;
  onDrainReplica: (deploymentId: string, replicaId: string, reason?: string) => Promise<InferenceReplicaRecord>;
  onBack: () => void;
  onOpenWorkload: (workloadId: string) => void;
  onNotify?: (message: string) => void;
}

function replicaTone(state: InferenceReplicaState): WorkloadStatus {
  switch (state) {
    case "ready":
      return "running";
    case "preemption_warn":
    case "draining":
    case "replacing":
      return "preempting";
    case "warming":
    case "provisioning":
      return "provisioning";
    default:
      return "cancelled";
  }
}

function deploymentTone(state: string): WorkloadStatus {
  switch (state) {
    case "active":
      return "running";
    case "scaled_to_zero":
    case "paused":
      return "queued";
    case "deleting":
      return "preempting";
    default:
      return "cancelled";
  }
}

function formatPct(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${Math.round(value * 100)}%`;
}

function formatContextTokens(tokens: number | null | undefined): string {
  if (tokens === null || tokens === undefined || !Number.isFinite(tokens) || tokens <= 0) return "—";
  if (tokens >= 1024 && tokens % 1024 === 0) return `${tokens / 1024}K`;
  if (tokens >= 1000) return `${Math.round(tokens / 1000)}K`;
  return String(tokens);
}

function formatClock(iso: string | undefined): string {
  if (!iso) return "";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return "";
  return dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

interface TelemetrySparkCardProps {
  title: string;
  unit: string;
  strokeVar: string;
  points: InferenceTelemetryPoint[];
  extract: (point: InferenceTelemetryPoint) => number | null | undefined;
  formatValue: (value: number) => string;
  floorZero?: boolean;
  ceiling?: number;
  referenceLine?: number;
  stepped?: boolean;
}

function TelemetrySparkCard({
  title,
  unit,
  strokeVar,
  points,
  extract,
  formatValue,
  floorZero = true,
  ceiling,
  referenceLine,
  stepped = false,
}: TelemetrySparkCardProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const series = points
    .map((point, index) => {
      const raw = extract(point);
      if (raw === null || raw === undefined || !Number.isFinite(raw)) return null;
      return { index, value: raw, observedAt: point.observed_at };
    })
    .filter((entry): entry is { index: number; value: number; observedAt: string } => entry !== null);

  const width = 360;
  const height = 104;
  const padL = 6;
  const padR = 6;
  const padT = 8;
  const padB = 8;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const activePoint =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < series.length
      ? series[hoverIdx]
      : series.length > 0
        ? series[series.length - 1]
        : null;
  const peak = series.length > 0 ? Math.max(...series.map((s) => s.value)) : null;

  const minVal = series.length > 0 ? (floorZero ? 0 : Math.min(...series.map((s) => s.value))) : 0;
  const maxRaw = series.length > 0 ? Math.max(...series.map((s) => s.value)) : 1;
  const maxVal = Math.max(
    ceiling !== undefined ? Math.max(ceiling, maxRaw) : Math.max(maxRaw, minVal + 1),
    referenceLine ?? 0,
  );
  const span = Math.max(maxVal - minVal, 1e-6);

  const yOf = (val: number) => padT + plotH - ((val - minVal) / span) * plotH;
  const xOf = (idx: number) => padL + (series.length <= 1 ? 0.5 : idx / (series.length - 1)) * plotW;

  let linePath = "";
  let areaPath = "";
  if (series.length >= 2) {
    const cmds: string[] = [];
    for (let i = 0; i < series.length; i++) {
      const x = xOf(i);
      const y = yOf(series[i].value);
      if (i === 0) {
        cmds.push(`M ${x.toFixed(1)},${y.toFixed(1)}`);
      } else if (stepped) {
        const prevY = yOf(series[i - 1].value);
        cmds.push(`L ${x.toFixed(1)},${prevY.toFixed(1)} L ${x.toFixed(1)},${y.toFixed(1)}`);
      } else {
        cmds.push(`L ${x.toFixed(1)},${y.toFixed(1)}`);
      }
    }
    linePath = cmds.join(" ");
    areaPath = `${linePath} L ${(padL + plotW).toFixed(1)},${(padT + plotH).toFixed(1)} L ${padL.toFixed(1)},${(padT + plotH).toFixed(1)} Z`;
  } else if (series.length === 1) {
    const y = yOf(series[0].value).toFixed(1);
    linePath = `M ${padL},${y} L ${padL + plotW},${y}`;
  }

  const refY = referenceLine !== undefined && referenceLine > 0 ? yOf(referenceLine) : null;
  const hoverCoord =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < series.length
      ? { x: xOf(hoverIdx), y: yOf(series[hoverIdx].value) }
      : null;

  return (
    <div className="inf-chart-cell">
      <div className="inf-chart-head">
        <span className="inf-chart-title">{title}</span>
        <div className="inf-chart-readout tabular">
          <strong>
            {activePoint !== null ? formatValue(activePoint.value) : "—"}
            {activePoint !== null && unit ? ` ${unit}` : ""}
          </strong>
          {hoverIdx !== null && activePoint && (
            <span className="inf-chart-time">{formatClock(activePoint.observedAt)}</span>
          )}
        </div>
      </div>

      <div className="inf-chart-plot">
        {series.length === 0 ? (
          <div className="inf-chart-empty">Waiting for scrape samples…</div>
        ) : (
          <svg
            className="inf-chart-svg"
            viewBox={`0 0 ${width} ${height}`}
            role="img"
            aria-label={`${title} telemetry history`}
            preserveAspectRatio="none"
            onMouseMove={(event) => {
              if (series.length === 0) return;
              const rect = event.currentTarget.getBoundingClientRect();
              const frac = Math.max(0, Math.min(1, (event.clientX - rect.left) / Math.max(rect.width, 1)));
              setHoverIdx(Math.round(frac * (series.length - 1)));
            }}
            onMouseLeave={() => setHoverIdx(null)}
          >
            {/* Architectural horizontal hairline grid */}
            {[0.25, 0.5, 0.75].map((ratio) => {
              const gy = (padT + plotH * ratio).toFixed(1);
              return (
                <line
                  key={ratio}
                  x1={padL}
                  x2={padL + plotW}
                  y1={gy}
                  y2={gy}
                  stroke="var(--hairline)"
                  strokeWidth={1}
                  vectorEffect="non-scaling-stroke"
                />
              );
            })}
            {refY !== null && (
              <line
                x1={padL}
                x2={padL + plotW}
                y1={refY.toFixed(1)}
                y2={refY.toFixed(1)}
                stroke="var(--border-strong)"
                strokeDasharray="4 4"
                strokeWidth={1}
                vectorEffect="non-scaling-stroke"
              />
            )}
            {areaPath && <path d={areaPath} fill={`var(${strokeVar})`} fillOpacity={0.1} />}
            {linePath && (
              <path
                d={linePath}
                fill="none"
                stroke={`var(${strokeVar})`}
                strokeWidth={1.75}
                vectorEffect="non-scaling-stroke"
              />
            )}
            {hoverCoord && (
              <>
                <line
                  x1={hoverCoord.x.toFixed(1)}
                  x2={hoverCoord.x.toFixed(1)}
                  y1={padT}
                  y2={padT + plotH}
                  stroke="var(--border-strong)"
                  strokeWidth={1}
                  vectorEffect="non-scaling-stroke"
                />
                <circle cx={hoverCoord.x.toFixed(1)} cy={hoverCoord.y.toFixed(1)} r={3} fill={`var(${strokeVar})`} />
              </>
            )}
          </svg>
        )}
      </div>

      <div className="inf-chart-foot tabular">
        <span>{series.length > 0 ? formatClock(series[0].observedAt) : "—"}</span>
        <span>
          {peak !== null ? `peak ${formatValue(peak)}${unit ? ` ${unit}` : ""}` : "no samples"} · {series.length} pts
        </span>
        <span>{series.length > 0 ? formatClock(series[series.length - 1].observedAt) : "—"}</span>
      </div>
    </div>
  );
}

export function InferenceDetailPage({
  deploymentId,
  loadDetail,
  loadShapes,
  onUpdate,
  onScale,
  onPause,
  onResume,
  onDelete,
  onRevealKey,
  onRotateKey,
  onDrainReplica,
  onBack,
  onOpenWorkload,
  onNotify,
}: InferenceDetailPageProps) {
  const [detail, setDetail] = useState<InferenceDeploymentDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"replicas" | "decisions" | "config">("replicas");
  const [showTerminated, setShowTerminated] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const [revealedKey, setRevealedKey] = useState<string | null>(null);
  const [rotatedKey, setRotatedKey] = useState<string | null>(null);
  const [copiedLabel, setCopiedLabel] = useState<string | null>(null);

  const [editOpen, setEditOpen] = useState(false);
  const [shapes, setShapes] = useState<AvailableShape[]>([]);
  const [playgroundOpen, setPlaygroundOpen] = useState(false);

  const [scaleOpen, setScaleOpen] = useState(false);
  const [scaleDesired, setScaleDesired] = useState("1");
  const [scaleMin, setScaleMin] = useState("1");
  const [scaleMax, setScaleMax] = useState("8");

  const [rotateConfirmOpen, setRotateConfirmOpen] = useState(false);
  const [deleteConfirmOpen, setDeleteConfirmOpen] = useState(false);
  const [confirmError, setConfirmError] = useState<string | null>(null);

  const fetchDetail = useCallback(
    async (signal?: AbortSignal, silent = false) => {
      if (!silent) setLoading(true);
      try {
        const res = await loadDetail(deploymentId, signal);
        if (signal?.aborted) return;
        setDetail(res);
        setError(null);
      } catch (err) {
        if (!signal?.aborted) {
          setError(err instanceof Error ? err.message : "Unable to load inference deployment");
        }
      } finally {
        if (!signal?.aborted && !silent) setLoading(false);
      }
    },
    [deploymentId, loadDetail],
  );

  useEffect(() => {
    const ctrl = new AbortController();
    void fetchDetail(ctrl.signal, false);
    const timer = globalThis.setInterval(() => {
      void fetchDetail(undefined, true);
    }, 5000);
    return () => {
      ctrl.abort();
      globalThis.clearInterval(timer);
    };
  }, [fetchDetail]);

  if (loading && !detail) {
    return <LoadingState label="Loading inference deployment" />;
  }
  if (!detail) {
    return (
      <div className="page-stack">
        <button type="button" className="button button-secondary button-small" onClick={onBack}>
          <ArrowLeft size={13} aria-hidden="true" /> Back to Inference
        </button>
        <ErrorCard
          error={error ?? "Deployment not found"}
          context={{ fallbackTitle: "Inference deployment unavailable" }}
        />
      </div>
    );
  }

  const { deployment, summary, replicas, decisions, can_manage: canManage } = detail;
  const telemetryHistory = detail.telemetry_history ?? [];
  const rawElarge =
    deployment.engine_spec.elarge_config && typeof deployment.engine_spec.elarge_config === "object"
      ? (deployment.engine_spec.elarge_config as Record<string, unknown>)
      : {};
  const innerElarge =
    (rawElarge.config as Record<string, unknown> | undefined) ??
    (rawElarge.elarge_model as Record<string, unknown> | undefined) ??
    (rawElarge.elm as Record<string, unknown> | undefined) ??
    rawElarge;
  const shardingCfg =
    innerElarge.sharding && typeof innerElarge.sharding === "object"
      ? (innerElarge.sharding as Record<string, unknown>)
      : {};
  const axisDims = Array.isArray(shardingCfg.axis_dims) ? shardingCfg.axis_dims : null;
  const baseValues =
    innerElarge.base_config && typeof innerElarge.base_config === "object"
      ? ((innerElarge.base_config as Record<string, unknown>).values as Record<string, unknown> | undefined)
      : undefined;
  const attnMechanism = typeof baseValues?.attn_mechanism === "string" ? baseValues.attn_mechanism : null;
  const moeMethod = typeof baseValues?.moe_method === "string" ? baseValues.moe_method : null;

  const stateOrder: Record<InferenceReplicaState, number> = {
    ready: 0,
    preemption_warn: 1,
    draining: 2,
    warming: 3,
    provisioning: 4,
    replacing: 5,
    terminated: 6,
  };
  const sortedReplicas = [...replicas].sort((a, b) => stateOrder[a.state] - stateOrder[b.state]);
  const terminatedCount = sortedReplicas.filter((r) => r.state === "terminated").length;
  const visibleReplicas = showTerminated ? sortedReplicas : sortedReplicas.filter((r) => r.state !== "terminated");
  const origin = typeof window !== "undefined" ? window.location.origin : "http://localhost:8080";
  const unifiedUrl = `${origin}${detail.unified_endpoint_path}`;
  const scopedUrl = `${origin}${detail.deployment_endpoint_path}`;

  const copyUrl = (label: string, value: string) => {
    void copyTextToClipboard(value).then((ok) => {
      if (ok) {
        setCopiedLabel(label);
        onNotify?.(`Copied ${label}`);
      }
    });
  };

  const handleOpenScale = () => {
    setScaleDesired(String(deployment.desired_replicas));
    setScaleMin(String(deployment.autoscale_policy.min_replicas));
    setScaleMax(String(deployment.autoscale_policy.max_replicas));
    setScaleOpen(true);
  };

  const handleSubmitScale = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusyAction("scale");
    try {
      await onScale(deployment.id, {
        desired_replicas: Number.parseInt(scaleDesired, 10) || 0,
        min_replicas: Number.parseInt(scaleMin, 10) || 0,
        max_replicas: Math.max(1, Number.parseInt(scaleMax, 10) || 1),
      });
      setScaleOpen(false);
      onNotify?.(`Scaled ${deployment.slug} to ${scaleDesired} replicas`);
      await fetchDetail(undefined, true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Scale request failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleTogglePause = async () => {
    setBusyAction("pause");
    try {
      if (deployment.state === "paused") {
        await onResume(deployment.id);
        onNotify?.(`Resumed ${deployment.slug}`);
      } else {
        await onPause(deployment.id);
        onNotify?.(`Paused ${deployment.slug}`);
      }
      await fetchDetail(undefined, true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to toggle pause state");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRevealKey = async () => {
    setBusyAction("reveal");
    try {
      const res = await onRevealKey(deployment.id);
      setRevealedKey(res.api_key);
      onNotify?.("API key revealed (logged in audit trail)");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to reveal deployment API key");
    } finally {
      setBusyAction(null);
    }
  };

  const handleConfirmRotate = async () => {
    setBusyAction("rotate");
    setConfirmError(null);
    try {
      const res = await onRotateKey(deployment.id);
      setRotatedKey(res.api_key);
      setRevealedKey(res.api_key);
      setRotateConfirmOpen(false);
      onNotify?.("Rotated shared deployment API key");
      await fetchDetail(undefined, true);
    } catch (err) {
      setConfirmError(err instanceof Error ? err.message : "Key rotation failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleConfirmDelete = async () => {
    setBusyAction("delete");
    setConfirmError(null);
    try {
      await onDelete(deployment.id);
      setDeleteConfirmOpen(false);
      onNotify?.(`Deleted inference deployment ${deployment.slug}`);
      onBack();
    } catch (err) {
      setConfirmError(err instanceof Error ? err.message : "Delete failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleDrainReplica = async (replicaId: string) => {
    setBusyAction(`drain:${replicaId}`);
    try {
      await onDrainReplica(deployment.id, replicaId, "operator requested drain & replace from dashboard");
      onNotify?.(`Draining and replacing replica ${replicaId}`);
      await fetchDetail(undefined, true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to drain replica");
    } finally {
      setBusyAction(null);
    }
  };

  return (
    <div className="page-stack">
      <section className="panel inf-detail-header">
        <div className="inf-detail-title-row">
          <div className="inf-detail-left">
            <div className="inf-breadcrumb">
              <button type="button" className="text-button" onClick={onBack}>
                <ArrowLeft size={12} aria-hidden="true" /> Inference
              </button>
              <span className="inf-spec-sep" aria-hidden="true">
                /
              </span>
              <span className="monospace">{deployment.slug}</span>
              <span className="inf-spec-sep" aria-hidden="true">
                ·
              </span>
              <span className="monospace">
                {deployment.org_id}/{deployment.project_id}
              </span>
            </div>
            <div className="inf-detail-heading">
              <h2>{deployment.name}</h2>
              <StatusBadge value={deployment.state} tone={deploymentTone(deployment.state)} />
            </div>
            <div className="inf-detail-sub monospace">
              {deployment.engine_spec.model} · {deployment.engine_spec.engine} · {deployment.capacity_policy.shape}{" "}
              {deployment.capacity_policy.capacity_class}
              {deployment.capacity_policy.spot_strict ? " strict" : ""}
              {deployment.capacity_policy.zones.length > 0 ? ` · ${deployment.capacity_policy.zones.join(", ")}` : ""} ·
              rev {deployment.revision}
            </div>
          </div>

          <div className="inf-topbar-actions">
            <button type="button" className="button button-primary" onClick={() => setPlaygroundOpen(true)}>
              <Terminal size={13} aria-hidden="true" /> Playground
            </button>
            {canManage && (
              <>
                <button type="button" className="button button-secondary" onClick={handleOpenScale}>
                  <SlidersHorizontal size={13} aria-hidden="true" /> Scale
                </button>
                <button
                  type="button"
                  className="button button-secondary"
                  disabled={busyAction === "pause"}
                  onClick={() => void handleTogglePause()}
                >
                  {deployment.state === "paused" ? (
                    <>
                      <Play size={13} aria-hidden="true" /> Resume
                    </>
                  ) : (
                    <>
                      <Pause size={13} aria-hidden="true" /> Pause
                    </>
                  )}
                </button>
                <button
                  type="button"
                  className="button button-secondary"
                  onClick={() => {
                    void loadShapes()
                      .then(setShapes)
                      .catch(() => {});
                    setEditOpen(true);
                  }}
                >
                  <Pencil size={13} aria-hidden="true" /> Edit
                </button>
                <button
                  type="button"
                  className="button inf-button-danger-quiet"
                  onClick={() => {
                    setConfirmError(null);
                    setDeleteConfirmOpen(true);
                  }}
                >
                  <Trash2 size={13} aria-hidden="true" /> Delete
                </button>
              </>
            )}
          </div>
        </div>
      </section>

      {error && <ErrorCard error={error} context={{ fallbackTitle: "Inference fleet error" }} />}
      {rotatedKey && <CopyOnce label="New Shared API Key" value={rotatedKey} />}

      {/* Compact Recessed Endpoint & Shared Key Bar */}
      <section className="panel inf-endpoint-banner">
        <div className="inf-endpoint-col">
          <div className="inf-field-label">Unified Router (OpenAI &amp; Anthropic)</div>
          <div className="inf-copy-row">
            <code className="monospace" data-testid="unified-endpoint-url">
              {unifiedUrl}
            </code>
            <button type="button" className="text-button" onClick={() => copyUrl("unified endpoint", unifiedUrl)}>
              <Copy size={11} aria-hidden="true" /> {copiedLabel === "unified endpoint" ? "Copied" : "Copy"}
            </button>
          </div>
          <div className="inf-copy-row inf-copy-sub">
            <span className="monospace">Scoped: {scopedUrl}</span>
            <button type="button" className="text-button" onClick={() => copyUrl("scoped endpoint", scopedUrl)}>
              <Copy size={11} aria-hidden="true" /> Copy
            </button>
          </div>
        </div>

        <div className="inf-endpoint-col">
          <div className="inf-field-label">
            <KeyRound size={11} aria-hidden="true" /> Shared Fleet API Key
          </div>
          <div className="inf-copy-row">
            <code className="monospace" data-testid="api-key-display">
              {revealedKey ?? deployment.api_key_prefix}
            </code>
            {canManage && (
              <>
                <button
                  type="button"
                  className="text-button"
                  disabled={busyAction === "reveal"}
                  onClick={() => void handleRevealKey()}
                >
                  <Eye size={11} aria-hidden="true" /> {revealedKey ? "Refresh" : "Reveal"}
                </button>
                {revealedKey && (
                  <button type="button" className="text-button" onClick={() => copyUrl("API key", revealedKey)}>
                    <Copy size={11} aria-hidden="true" /> Copy
                  </button>
                )}
                <button
                  type="button"
                  className="text-button"
                  onClick={() => {
                    setConfirmError(null);
                    setRotateConfirmOpen(true);
                  }}
                >
                  <RefreshCw size={11} aria-hidden="true" /> Rotate
                </button>
              </>
            )}
          </div>
          <div className="inf-copy-sub">Rotated {formatDateTime(deployment.api_key_rotated_at)}</div>
        </div>
      </section>

      {/* Native Eyvan MetricCard KPI Strip */}
      <section className="metric-grid" aria-label="Deployment telemetry summary">
        <div data-testid="kpi-replicas">
          <MetricCard
            label="Ready Replicas"
            value={`${summary.ready_replicas} / ${deployment.desired_replicas}`}
            delta={
              summary.warming_replicas + summary.provisioning_replicas > 0
                ? `${summary.warming_replicas + summary.provisioning_replicas} booting`
                : "steady"
            }
            deltaTone={summary.warming_replicas + summary.provisioning_replicas > 0 ? "warning" : "positive"}
            detail={`min ${deployment.autoscale_policy.min_replicas} · max ${deployment.autoscale_policy.max_replicas} · ${summary.preemption_warn_replicas} warn · ${summary.draining_replicas} drain`}
            tone={summary.ready_replicas > 0 ? "positive" : "warning"}
          />
        </div>
        <MetricCard
          label="Throughput"
          value={`${summary.total_tokens_per_second.toFixed(1)} tok/s`}
          detail="aggregate across ready replicas"
          tone="accent"
        />
        <MetricCard
          label="Active / Queued"
          value={`${summary.total_running_requests} / ${summary.total_waiting_requests}`}
          detail="live in-flight requests"
          tone={summary.total_waiting_requests > 0 ? "warning" : "neutral"}
        />
        <MetricCard
          label="Prefix Cache Hit"
          value={formatPct(summary.mean_prefix_hit_rate)}
          delta={summary.mean_ttft_ms != null ? `TTFT ${Math.round(summary.mean_ttft_ms)} ms` : undefined}
          deltaTone="neutral"
          detail="prefix-aware router + engine hit"
          tone={summary.mean_prefix_hit_rate != null && summary.mean_prefix_hit_rate >= 0.5 ? "positive" : "neutral"}
        />
        <MetricCard
          label="Mean KV Cache"
          value={formatPct(summary.mean_kv_utilization)}
          detail={`soft knee ${formatPct(deployment.router_policy.kv_soft_limit)}`}
          tone={
            summary.mean_kv_utilization != null && summary.mean_kv_utilization >= deployment.router_policy.kv_soft_limit
              ? "warning"
              : "neutral"
          }
        />
      </section>

      {/* Live Telemetry History Charts — architectural 2x2 grid using Eyvan tokens */}
      <section className="panel data-panel" data-testid="inference-telemetry-history">
        <div className="panel-header">
          <div>
            <h2>Live Telemetry History</h2>
            <p>Hover any chart for exact timestamped values ({telemetryHistory.length} rolling samples · 5s refresh)</p>
          </div>
        </div>
        <div className="inf-charts-grid">
          <TelemetrySparkCard
            title="Throughput"
            unit="tok/s"
            strokeVar="--accent"
            points={telemetryHistory}
            extract={(p) => p.total_tokens_per_second}
            formatValue={(v) => v.toFixed(1)}
          />
          <TelemetrySparkCard
            title="Mean TTFT"
            unit="ms"
            strokeVar="--violet"
            points={telemetryHistory}
            extract={(p) => p.mean_ttft_ms}
            formatValue={(v) => `${Math.round(v)}`}
          />
          <TelemetrySparkCard
            title="Prefix Cache Hit"
            unit="%"
            strokeVar="--ok"
            points={telemetryHistory}
            extract={(p) => (p.mean_prefix_hit_rate != null ? p.mean_prefix_hit_rate * 100 : null)}
            formatValue={(v) => `${Math.round(v)}`}
            ceiling={100}
          />
          <TelemetrySparkCard
            title="Ready Replicas"
            unit={`/ ${deployment.desired_replicas}`}
            strokeVar="--amber"
            points={telemetryHistory}
            extract={(p) => p.ready_replicas}
            formatValue={(v) => `${Math.round(v)}`}
            ceiling={Math.max(1, deployment.desired_replicas)}
            referenceLine={deployment.desired_replicas}
            stepped
          />
        </div>
      </section>

      {/* Engine, Sharding & Policy Specs — clean hairline definition matrix */}
      <section className="panel data-panel" data-testid="inference-specs-section">
        <div className="panel-header">
          <div>
            <h2>Deployment Specs &amp; Policies</h2>
            <p>
              {deployment.org_id}/{deployment.project_id} · rev {deployment.revision}
            </p>
          </div>
        </div>
        <dl className="inf-specs-grid">
          <div className="inf-spec-cell">
            <dt>Model &amp; Engine</dt>
            <dd className="monospace">{deployment.engine_spec.model}</dd>
            <span className="inf-spec-meta">
              {deployment.engine_spec.engine} · {deployment.engine_spec.dtype} · port {deployment.engine_spec.port}
            </span>
          </div>
          <div className="inf-spec-cell">
            <dt>Context &amp; Concurrency</dt>
            <dd className="monospace">
              {formatContextTokens(deployment.engine_spec.max_model_len)} ctx ·{" "}
              {deployment.engine_spec.max_num_seqs ?? "auto"} seqs
            </dd>
            <span className="inf-spec-meta">
              batch {deployment.engine_spec.max_num_batched_tokens ?? "auto"} tok · HBM{" "}
              {formatPct(deployment.engine_spec.hbm_utilization)} · prefix{" "}
              {deployment.engine_spec.enable_prefix_caching ? "on" : "off"}
            </span>
          </div>
          <div className="inf-spec-cell">
            <dt>Sharding &amp; Kernels</dt>
            <dd className="monospace">
              {axisDims ? `[${axisDims.join(", ")}]` : `tp=${deployment.engine_spec.tensor_parallel_size ?? "auto"}`}
            </dd>
            <span className="inf-spec-meta">
              {[attnMechanism, moeMethod].filter(Boolean).join(" · ") || "default kernels"}
            </span>
          </div>
          <div className="inf-spec-cell">
            <dt>Parsers &amp; Cache URI</dt>
            <dd className="monospace">
              {deployment.engine_spec.reasoning_parser ?? "none"} / {deployment.engine_spec.tool_parser ?? "none"}
            </dd>
            <span
              className="inf-spec-meta monospace inf-truncate"
              title={deployment.engine_spec.compilation_cache_uri ?? ""}
            >
              {deployment.engine_spec.compilation_cache_uri ?? "auto compilation cache"}
            </span>
          </div>
          <div className="inf-spec-cell">
            <dt>Autoscale &amp; Spot Drain</dt>
            <dd className="monospace">
              min {deployment.autoscale_policy.min_replicas} → target {deployment.desired_replicas} → max{" "}
              {deployment.autoscale_policy.max_replicas}
            </dd>
            <span className="inf-spec-meta">
              overlap {Math.round(deployment.drain_policy.soft_overlap_fraction * 100)}% (max{" "}
              {deployment.drain_policy.max_soft_overlap_s}s) · surge +{deployment.drain_policy.max_surge_replicas}
            </span>
          </div>
          <div className="inf-spec-cell">
            <dt>Capacity &amp; Zones</dt>
            <dd className="monospace">
              {deployment.capacity_policy.shape} · {deployment.capacity_policy.capacity_class}
              {deployment.capacity_policy.spot_strict ? " strict" : ""}
            </dd>
            <span className="inf-spec-meta monospace">
              {deployment.capacity_policy.zones.length > 0
                ? deployment.capacity_policy.zones.join(", ")
                : "all matching zones"}
            </span>
          </div>
        </dl>
      </section>

      {/* Tabs: Replicas / Audit Decisions / eLarge & OS Flags using native segmented control */}
      <section className="panel data-panel">
        <div className="panel-header">
          <div className="segmented" role="group" aria-label="Deployment sections">
            <button
              type="button"
              aria-pressed={activeTab === "replicas"}
              className={activeTab === "replicas" ? "segment-active" : undefined}
              onClick={() => setActiveTab("replicas")}
            >
              Replicas ({replicas.length - terminatedCount})
            </button>
            <button
              type="button"
              aria-pressed={activeTab === "decisions"}
              className={activeTab === "decisions" ? "segment-active" : undefined}
              onClick={() => setActiveTab("decisions")}
            >
              Audit Decisions ({decisions.length})
            </button>
            <button
              type="button"
              aria-pressed={activeTab === "config"}
              className={activeTab === "config" ? "segment-active" : undefined}
              onClick={() => setActiveTab("config")}
            >
              eLarge &amp; OS Flags ({Object.keys(deployment.engine_spec.environment).length})
            </button>
          </div>
          {activeTab === "replicas" && terminatedCount > 0 && (
            <button type="button" className="text-button" onClick={() => setShowTerminated((v) => !v)}>
              {showTerminated ? "Hide" : "Show"} {terminatedCount} terminated
            </button>
          )}
        </div>

        {activeTab === "replicas" ? (
          visibleReplicas.length === 0 ? (
            <EmptyState
              title="No active replicas provisioned yet"
              detail={
                deployment.state === "scaled_to_zero"
                  ? "This fleet is scaled to zero and will wake automatically on the first request."
                  : "Eyvan's inference controller is provisioning Spot replicas across your configured zones."
              }
            />
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Replica</th>
                    <th>State</th>
                    <th>Zone / Endpoint</th>
                    <th>Active</th>
                    <th>Cache</th>
                    <th>Tok/s</th>
                    <th>Status / Notice</th>
                    {canManage && <th>Action</th>}
                  </tr>
                </thead>
                <tbody>
                  {visibleReplicas.map((rep) => (
                    <tr key={rep.replica_id} data-testid={`replica-row-${rep.replica_id}`}>
                      <td>
                        <button
                          type="button"
                          className="text-button monospace"
                          title={rep.replica_id}
                          onClick={() => onOpenWorkload(rep.replica_id)}
                        >
                          {rep.replica_id.length > 22
                            ? `${rep.replica_id.slice(0, 12)}…${rep.replica_id.slice(-6)}`
                            : rep.replica_id}
                        </button>
                        {rep.is_surge && <span className="inf-surge-tag">surge</span>}
                      </td>
                      <td>
                        <StatusBadge value={rep.state} tone={replicaTone(rep.state)} />
                      </td>
                      <td className="monospace">
                        <div>{rep.zone ?? "—"}</div>
                        <small className="muted">{rep.endpoint_url ?? "pending endpoint"}</small>
                      </td>
                      <td className="monospace tabular">
                        {rep.telemetry.running_requests} / {rep.telemetry.waiting_requests}
                      </td>
                      <td className="monospace tabular">
                        <div>{formatPct(rep.telemetry.engine_cache_hit_rate)} hit</div>
                        <small className="muted">KV {formatPct(rep.telemetry.kv_cache_utilization)}</small>
                      </td>
                      <td className="monospace tabular">
                        {rep.telemetry.tokens_per_second != null ? rep.telemetry.tokens_per_second.toFixed(1) : "—"}
                      </td>
                      <td>
                        {rep.interruption_notice ? (
                          <div className="inf-warn-cell">
                            <AlertTriangle size={12} aria-hidden="true" />
                            <span>
                              {rep.interruption_notice.kind}
                              {rep.interruption_notice.notice_window_s != null
                                ? ` (${rep.interruption_notice.notice_window_s}s)`
                                : ""}
                            </span>
                            {rep.replaced_by_replica_id && (
                              <small className="muted monospace">→ {rep.replaced_by_replica_id}</small>
                            )}
                          </div>
                        ) : (
                          <span className="muted">—</span>
                        )}
                      </td>
                      {canManage && (
                        <td className="nowrap">
                          {rep.state !== "draining" && rep.state !== "replacing" && rep.state !== "terminated" ? (
                            <button
                              type="button"
                              className="button button-secondary"
                              disabled={busyAction === `drain:${rep.replica_id}`}
                              onClick={() => void handleDrainReplica(rep.replica_id)}
                            >
                              Drain &amp; Replace
                            </button>
                          ) : (
                            <span className="muted">—</span>
                          )}
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        ) : activeTab === "decisions" ? (
          decisions.length === 0 ? (
            <EmptyState
              title="No scaling or preemption decisions yet"
              detail="Every scale-out, scale-in, scale-to-zero, proactive preemption replacement, and drain decision is recorded here."
            />
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Time</th>
                    <th>Decision</th>
                    <th>Replicas</th>
                    <th>Replica</th>
                    <th>Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {decisions.map((dec) => (
                    <tr key={dec.sequence}>
                      <td className="mono">{dec.sequence}</td>
                      <td>{formatDateTime(dec.decided_at)}</td>
                      <td>
                        <span className="wf-pill wf-pill-flow">{dec.kind}</span>
                      </td>
                      <td className="mono">
                        {dec.from_replicas} → {dec.to_replicas}
                      </td>
                      <td className="mono">
                        {dec.replica_id ?? "—"}
                        {dec.replacement_replica_id ? ` → ${dec.replacement_replica_id}` : ""}
                      </td>
                      <td>{dec.reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        ) : (
          <div className="page-stack">
            <div className="inf-fieldset">
              <div className="inf-field-label">Compilation Cache &amp; OS Environment Flags</div>
              <small className="muted">
                Compilation Cache URI:{" "}
                <code className="mono">
                  {deployment.engine_spec.compilation_cache_uri ?? "(none — uses env or EasyDeL auto-cache)"}
                </code>
                {deployment.engine_spec.workflow_id && (
                  <>
                    {" "}
                    · Linked Workflow:{" "}
                    <code className="mono">
                      {deployment.engine_spec.workflow_id}
                      {deployment.engine_spec.workflow_version ? `@v${deployment.engine_spec.workflow_version}` : ""}
                    </code>
                  </>
                )}
              </small>
              {Object.keys(deployment.engine_spec.environment).length === 0 ? (
                <p className="muted">
                  No custom OS environment flags configured. Click Edit to add JAX/eJKernel CC or XLA flags.
                </p>
              ) : (
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>OS Flag</th>
                        <th>Value</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(deployment.engine_spec.environment).map(([key, value]) => (
                        <tr key={key}>
                          <td className="mono">{key}</td>
                          <td className="mono">{value}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
            {deployment.engine_spec.elarge_config && (
              <div className="inf-fieldset">
                <div className="inf-field-label">EasyDeL eLarge Config (YAML)</div>
                <pre className="inf-code-block">{serializeYaml(deployment.engine_spec.elarge_config)}</pre>
              </div>
            )}
          </div>
        )}
      </section>

      {/* Quick Scale Modal */}
      {scaleOpen && (
        <div className="modal-layer" role="presentation">
          <button
            type="button"
            className="modal-scrim"
            aria-label="Close scale dialog"
            onClick={() => setScaleOpen(false)}
          />
          <div className="modal modal-narrow" role="dialog" aria-modal="true" aria-label="Scale Inference Fleet">
            <div className="modal-header">
              <h2>Scale {deployment.slug}</h2>
            </div>
            <form className="modal-body inf-form" onSubmit={(e) => void handleSubmitScale(e)}>
              <label className="field">
                <span>Desired Replicas</span>
                <input
                  type="number"
                  min={0}
                  max={256}
                  value={scaleDesired}
                  onChange={(e) => setScaleDesired(e.target.value)}
                />
              </label>
              <div className="inf-grid-2">
                <label className="field">
                  <span>Min Replicas</span>
                  <input
                    type="number"
                    min={0}
                    max={256}
                    value={scaleMin}
                    onChange={(e) => setScaleMin(e.target.value)}
                  />
                </label>
                <label className="field">
                  <span>Max Replicas</span>
                  <input
                    type="number"
                    min={1}
                    max={256}
                    value={scaleMax}
                    onChange={(e) => setScaleMax(e.target.value)}
                  />
                </label>
              </div>
              <div className="modal-footer">
                <button type="button" className="button button-secondary" onClick={() => setScaleOpen(false)}>
                  Cancel
                </button>
                <button type="submit" className="button button-primary" disabled={busyAction === "scale"}>
                  Apply Scale
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      <InferenceDeploymentDrawer
        open={editOpen}
        editing={deployment}
        shapes={shapes}
        onClose={() => setEditOpen(false)}
        onCreate={async () => {}}
        onUpdate={async (id, patch) => {
          await onUpdate(id, patch);
          onNotify?.(`Updated ${deployment.slug}`);
          await fetchDetail(undefined, true);
        }}
      />

      <InferencePlaygroundDrawer
        open={playgroundOpen}
        deployment={deployment}
        revealedApiKey={revealedKey}
        onClose={() => setPlaygroundOpen(false)}
      />

      <ConfirmDialog
        open={rotateConfirmOpen}
        title={`Rotate API key for ${deployment.slug}`}
        consequence="The previous shared API key stops authenticating immediately at /inference/v1. New replicas receive the rotated key automatically."
        confirmLabel="Rotate Shared Key"
        busy={busyAction === "rotate"}
        error={confirmError}
        onConfirm={() => void handleConfirmRotate()}
        onCancel={() => setRotateConfirmOpen(false)}
      />

      <ConfirmDialog
        open={deleteConfirmOpen}
        title={`Delete ${deployment.slug}`}
        consequence={`This cancels all active replicas and permanently deletes managed inference deployment "${deployment.slug}".`}
        confirmLabel="Delete Fleet"
        confirmPhrase={deployment.slug}
        busy={busyAction === "delete"}
        error={confirmError}
        onConfirm={() => void handleConfirmDelete()}
        onCancel={() => setDeleteConfirmOpen(false)}
      />
    </div>
  );
}
