// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useCallback, useMemo, useState } from "react";

import { ConfirmDialog } from "../components/ConfirmDialog";
import { CopyOnce } from "../components/CopyOnce";
import { serializeYaml } from "../components/easydel/yamlSync";
import { InferenceDeploymentDrawer } from "../components/InferenceDeploymentDrawer";
import { InferencePlaygroundDrawer } from "../components/InferencePlaygroundDrawer";
import { MetricCard } from "../components/MetricCard";
import { LoadingState } from "../components/PageState";
import { ModalShell, Panel } from "../components/ui";
import { formatDateTime } from "../lib/format";
import { useAsyncAction, usePolledResource } from "../lib/usePolledResource";
import type * as T from "../types";
import * as S from "./ConnectAgentPanel";
import { DEPLOY_TONE, fmtCtx, unwrapElarge } from "./InferencePage";

export interface InferenceDetailPageProps {
  deploymentId: string;
  loadDetail: (deploymentId: string, signal?: AbortSignal) => Promise<T.InferenceDeploymentDetailResponse>;
  loadShapes: () => Promise<T.AvailableShape[]>;
  onUpdate: (deploymentId: string, patch: T.InferenceDeploymentUpdateRequest) => Promise<T.InferenceDeploymentRecord>;
  onScale: (deploymentId: string, input: T.InferenceDeploymentScaleRequest) => Promise<T.InferenceDeploymentRecord>;
  onPause: (deploymentId: string) => Promise<T.InferenceDeploymentRecord>;
  onResume: (deploymentId: string) => Promise<T.InferenceDeploymentRecord>;
  onDelete: (deploymentId: string) => Promise<void>;
  onRevealKey: (deploymentId: string) => Promise<T.InferenceApiKeyResponse>;
  onRotateKey: (deploymentId: string) => Promise<T.InferenceApiKeyResponse>;
  onDrainReplica: (deploymentId: string, replicaId: string, reason?: string) => Promise<T.InferenceReplicaRecord>;
  onBack: () => void;
  onOpenWorkload: (workloadId: string) => void;
  onNotify?: (message: string) => void;
}

const REPLICA_META: Record<T.InferenceReplicaState, [T.WorkloadStatus, number]> = {
  ready: ["running", 0],
  preemption_warn: ["preempting", 1],
  draining: ["preempting", 2],
  warming: ["provisioning", 3],
  provisioning: ["provisioning", 4],
  replacing: ["preempting", 5],
  terminated: ["cancelled", 6],
};
const NS = { vectorEffect: "non-scaling-stroke" as const };
const GRID_Y = [30, 52, 74];
const REP_HEADERS = "Replica,State,Zone / Endpoint,Active,Cache,Tok/s,Status / Notice".split(",");
const fmtInt = (v: number) => `${Math.round(v)}`;
const fmtClock = (iso?: string) => {
  const dt = iso ? new Date(iso) : null;
  return dt && !Number.isNaN(dt.getTime())
    ? dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    : "";
};
type SparkSpec = [
  string,
  string,
  string,
  (p: T.InferenceTelemetryPoint) => number | null | undefined,
  (v: number) => string,
  number?,
  number?,
  boolean?,
];
const DECISION_COLS = S.cols<T.InferenceDecisionRecord>([
  ["seq", "#", (d) => d.sequence, "mono"],
  ["time", "Time", (d) => formatDateTime(d.decided_at)],
  ["kind", "Decision", (d) => <span className="wf-pill wf-pill-flow">{d.kind}</span>],
  ["reps", "Replicas", (d) => `${d.from_replicas} → ${d.to_replicas}`, "mono"],
  [
    "rep",
    "Replica",
    (d) => `${d.replica_id ?? "—"}${d.replacement_replica_id ? ` → ${d.replacement_replica_id}` : ""}`,
    "mono",
  ],
  ["reason", "Reason", (d) => d.reason],
]);
const ENV_COLS = S.cols<[string, string]>([
  ["k", "OS Flag", ([k]) => k, "mono"],
  ["v", "Value", ([, v]) => v, "mono"],
]);

function TelemetrySparkCard({ spec, points }: { spec: SparkSpec; points: T.InferenceTelemetryPoint[] }) {
  const [title, unit, strokeVar, extract, fmt, ceiling, refLine, stepped = false] = spec;
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [pts, peak, xOf, yOf, line, area, refY] = useMemo(() => {
    const arr = points.flatMap((pt) => {
      const v = extract(pt);
      return v != null && Number.isFinite(v) ? ([[v, pt.observed_at]] as Array<[number, string]>) : [];
    });
    const pk = arr.length ? Math.max(...arr.map(([v]) => v)) : null;
    const span = Math.max(
      ceiling !== undefined ? Math.max(ceiling, pk ?? 1) : Math.max(pk ?? 1, 1),
      refLine ?? 0,
      1e-6,
    );
    const [yFn, xFn] = [
      (v: number) => 96 - (v / span) * 88,
      (i: number) => 6 + (arr.length <= 1 ? 0.5 : i / (arr.length - 1)) * 348,
    ];
    const l =
      arr.length >= 2
        ? arr
            .map(([v], i) => {
              const [x, y] = [xFn(i).toFixed(1), yFn(v).toFixed(1)];
              return !i
                ? `M ${x},${y}`
                : stepped
                  ? `L ${x},${yFn(arr[i - 1][0]).toFixed(1)} L ${x},${y}`
                  : `L ${x},${y}`;
            })
            .join(" ")
        : arr.length === 1
          ? `M 6,${yFn(arr[0][0]).toFixed(1)} L 354,${yFn(arr[0][0]).toFixed(1)}`
          : "";
    return [
      arr,
      pk,
      xFn,
      yFn,
      l,
      arr.length >= 2 ? `${l} L 354.0,96.0 L 6.0,96.0 Z` : "",
      refLine && refLine > 0 ? yFn(refLine) : null,
    ] as const;
  }, [points, extract, ceiling, refLine, stepped]);
  const idx = hoverIdx !== null && hoverIdx >= 0 && hoverIdx < pts.length ? hoverIdx : null;
  const active = idx !== null ? pts[idx] : (pts[pts.length - 1] ?? null);
  const [hx, hy] = idx !== null ? [xOf(idx).toFixed(1), yOf(pts[idx][0]).toFixed(1)] : [null, null];
  const suf = unit ? ` ${unit}` : "";
  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setHoverIdx(Math.round(Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(r.width, 1))) * (pts.length - 1)));
  };
  return (
    <div className="inf-chart-cell">
      <div className="inf-chart-head">
        <span className="inf-chart-title">{title}</span>
        <div className="inf-chart-readout tabular">
          <strong>{active ? `${fmt(active[0])}${suf}` : "—"}</strong>
          {idx !== null && active && <span className="inf-chart-time">{fmtClock(active[1])}</span>}
        </div>
      </div>
      <div className="inf-chart-plot">
        {pts.length === 0 ? (
          <div className="inf-chart-empty">Waiting for scrape samples…</div>
        ) : (
          <svg
            className="inf-chart-svg"
            viewBox="0 0 360 104"
            role="img"
            aria-label={`${title} telemetry history`}
            preserveAspectRatio="none"
            onMouseMove={onMove}
            onMouseLeave={() => setHoverIdx(null)}
          >
            {GRID_Y.map((y) => (
              <line key={y} x1={6} x2={354} y1={y} y2={y} stroke="var(--hairline)" strokeWidth={1} {...NS} />
            ))}
            {refY !== null && (
              <line
                x1={6}
                x2={354}
                y1={refY.toFixed(1)}
                y2={refY.toFixed(1)}
                stroke="var(--border-strong)"
                strokeDasharray="4 4"
                strokeWidth={1}
                {...NS}
              />
            )}
            {area && <path d={area} fill={`var(${strokeVar})`} fillOpacity={0.1} />}
            {line && <path d={line} fill="none" stroke={`var(${strokeVar})`} strokeWidth={1.75} {...NS} />}
            {hx && hy && (
              <>
                <line x1={hx} x2={hx} y1={8} y2={96} stroke="var(--border-strong)" strokeWidth={1} {...NS} />
                <circle cx={hx} cy={hy} r={3} fill={`var(${strokeVar})`} />
              </>
            )}
          </svg>
        )}
      </div>
      <div className="inf-chart-foot tabular">
        <span>{pts.length ? fmtClock(pts[0][1]) : "—"}</span>
        <span>
          {peak !== null ? `peak ${fmt(peak)}${suf}` : "no samples"} · {pts.length} pts
        </span>
        <span>{pts.length ? fmtClock(pts[pts.length - 1][1]) : "—"}</span>
      </div>
    </div>
  );
}

export function InferenceDetailPage(p: InferenceDetailPageProps) {
  const [st, patchSt, setSt] = S.usePatch({
    tab: "replicas" as "replicas" | "decisions" | "config",
    showTerminated: false,
    busyKey: null as string | null,
    revealed: null as string | null,
    rotated: null as string | null,
    modal: null as null | "edit" | "playground" | "rotate" | "delete" | { desired: string; min: string; max: string },
    shapes: [] as T.AvailableShape[],
  });
  const [copiedId, copy] = S.useCopied(p.onNotify);
  const [pageAct, confirmAct] = [useAsyncAction(), useAsyncAction()];
  const loadDep = useCallback((sig: AbortSignal) => p.loadDetail(p.deploymentId, sig), [p.deploymentId, p.loadDetail]);
  const detailRes = usePolledResource(loadDep, { deps: [p.deploymentId], pollMs: 5000 });
  const detail = detailRes.data ?? null;
  const error = detailRes.errorMessage ?? pageAct.error;
  const { visibleReplicas, terminatedCount } = useMemo(() => {
    const sorted = detail
      ? [...detail.replicas].sort((a, b) => REPLICA_META[a.state][1] - REPLICA_META[b.state][1])
      : [];
    const active = sorted.filter((r) => r.state !== "terminated");
    return { visibleReplicas: st.showTerminated ? sorted : active, terminatedCount: sorted.length - active.length };
  }, [detail, st.showTerminated]);

  if (detailRes.loading && !detail) return <LoadingState label="Loading inference deployment" />;
  if (!detail) {
    return (
      <div className="page-stack">
        {S.uiBtn(Ic.ArrowLeft, "Back to Inference", p.onBack, "sm")}
        {S.errCard(error ?? "Deployment not found", "Inference deployment unavailable")}
      </div>
    );
  }

  const { deployment: dep, summary: sm, replicas, decisions, can_manage: canManage } = detail;
  const { engine_spec: ep, capacity_policy: cp, autoscale_policy: ap, drain_policy: dp, router_policy: rp } = dep;
  const telemetry = detail.telemetry_history ?? [];
  const innerE = unwrapElarge(ep.elarge_config);
  const dims = S.asMap(innerE.sharding).axis_dims;
  const axisDims = Array.isArray(dims) ? (dims as unknown[]) : null;
  const bv = S.asMap(S.asMap(innerE.base_config).values);
  const kernelMeta = [bv.attn_mechanism, bv.moe_method].filter((v): v is string => typeof v === "string").join(" · ");
  const origin = typeof window !== "undefined" ? window.location.origin : "http://localhost:8080";
  const [unifiedUrl, scopedUrl] = [
    `${origin}${detail.unified_endpoint_path}`,
    `${origin}${detail.deployment_endpoint_path}`,
  ];
  const envEntries = Object.entries(ep.environment);
  const booting = sm.warming_replicas + sm.provisioning_replicas;
  const scaleForm = st.modal && typeof st.modal === "object" ? st.modal : null;
  const isDelete = st.modal === "delete";
  const exec = (key: string, fn: () => Promise<unknown>, ok: string, err: string, reload = true, act = pageAct) => {
    patchSt({ busyKey: key });
    void act
      .run(async () => {
        await fn();
        p.onNotify?.(ok);
        if (reload) detailRes.reload();
      }, err)
      .finally(() => patchSt({ busyKey: null }));
  };
  const openConfirm = (kind: "rotate" | "delete") => {
    confirmAct.clearError();
    patchSt({ modal: kind });
  };
  const submitScale = () => {
    if (!scaleForm) return;
    const body = {
      desired_replicas: Number.parseInt(scaleForm.desired, 10) || 0,
      min_replicas: Number.parseInt(scaleForm.min, 10) || 0,
      max_replicas: Math.max(1, Number.parseInt(scaleForm.max, 10) || 1),
    };
    exec(
      "scale",
      async () => {
        await p.onScale(dep.id, body);
        patchSt({ modal: null });
      },
      `Scaled ${dep.slug} to ${scaleForm.desired} replicas`,
      "Scale request failed",
    );
  };
  const runConfirm = () =>
    isDelete
      ? exec(
          "delete",
          async () => {
            await p.onDelete(dep.id);
            patchSt({ modal: null });
            p.onBack();
          },
          `Deleted inference deployment ${dep.slug}`,
          "Delete failed",
          false,
          confirmAct,
        )
      : exec(
          "rotate",
          async () => {
            const { api_key } = await p.onRotateKey(dep.id);
            patchSt({ revealed: api_key, rotated: api_key, modal: null });
          },
          "Rotated shared deployment API key",
          "Key rotation failed",
          true,
          confirmAct,
        );

  const extraKpis = S.stats([
    ["Throughput", `${sm.total_tokens_per_second.toFixed(1)} tok/s`, "aggregate across ready replicas", "accent"],
    [
      "Active / Queued",
      `${sm.total_running_requests} / ${sm.total_waiting_requests}`,
      "live in-flight requests",
      sm.total_waiting_requests > 0 ? "warning" : "neutral",
    ],
    [
      "Prefix Cache Hit",
      S.fmtPct(sm.mean_prefix_hit_rate),
      "prefix-aware router + engine hit",
      sm.mean_prefix_hit_rate != null && sm.mean_prefix_hit_rate >= 0.5 ? "positive" : "neutral",
      sm.mean_ttft_ms != null ? `TTFT ${Math.round(sm.mean_ttft_ms)} ms` : undefined,
      "neutral",
    ],
    [
      "Mean KV Cache",
      S.fmtPct(sm.mean_kv_utilization),
      `soft knee ${S.fmtPct(rp.kv_soft_limit)}`,
      sm.mean_kv_utilization != null && sm.mean_kv_utilization >= rp.kv_soft_limit ? "warning" : "neutral",
    ],
  ]);
  const sparkSpecs: SparkSpec[] = [
    ["Throughput", "tok/s", "--accent", (pt) => pt.total_tokens_per_second, (v) => v.toFixed(1)],
    ["Mean TTFT", "ms", "--violet", (pt) => pt.mean_ttft_ms, fmtInt],
    [
      "Prefix Cache Hit",
      "%",
      "--ok",
      (pt) => (pt.mean_prefix_hit_rate != null ? pt.mean_prefix_hit_rate * 100 : null),
      fmtInt,
      100,
    ],
    [
      "Ready Replicas",
      `/ ${dep.desired_replicas}`,
      "--amber",
      (pt) => pt.ready_replicas,
      fmtInt,
      Math.max(1, dep.desired_replicas),
      dep.desired_replicas,
      true,
    ],
  ];
  const specCells: Array<[string, string, string, string?, string?]> = [
    ["Model & Engine", ep.model, `${ep.engine} · ${ep.dtype} · port ${ep.port}`],
    [
      "Context & Concurrency",
      `${fmtCtx(ep.max_model_len)} ctx · ${ep.max_num_seqs ?? "auto"} seqs`,
      `batch ${ep.max_num_batched_tokens ?? "auto"} tok · HBM ${S.fmtPct(ep.hbm_utilization)} · prefix ${ep.enable_prefix_caching ? "on" : "off"}`,
    ],
    [
      "Sharding & Kernels",
      axisDims ? `[${axisDims.join(", ")}]` : `tp=${ep.tensor_parallel_size ?? "auto"}`,
      kernelMeta || "default kernels",
    ],
    [
      "Parsers & Cache URI",
      `${ep.reasoning_parser ?? "none"} / ${ep.tool_parser ?? "none"}`,
      ep.compilation_cache_uri ?? "auto compilation cache",
      "inf-spec-meta monospace inf-truncate",
      ep.compilation_cache_uri ?? "",
    ],
    [
      "Autoscale & Spot Drain",
      `min ${ap.min_replicas} → target ${dep.desired_replicas} → max ${ap.max_replicas}`,
      `overlap ${Math.round(dp.soft_overlap_fraction * 100)}% (max ${dp.max_soft_overlap_s}s) · surge +${dp.max_surge_replicas}`,
    ],
    [
      "Capacity & Zones",
      `${cp.shape} · ${cp.capacity_class}${cp.spot_strict ? " strict" : ""}`,
      cp.zones.length > 0 ? cp.zones.join(", ") : "all matching zones",
      "inf-spec-meta monospace",
    ],
  ];
  const tabs: ReadonlyArray<readonly ["replicas" | "decisions" | "config", string]> = [
    ["replicas", `Replicas (${replicas.length - terminatedCount})`],
    ["decisions", `Audit Decisions (${decisions.length})`],
    ["config", `eLarge & OS Flags (${envEntries.length})`],
  ];
  const renderReplica = (rep: T.InferenceReplicaRecord) => {
    const { replica_id: id, telemetry: tm, interruption_notice: n } = rep;
    const drainable = !["draining", "replacing", "terminated"].includes(rep.state);
    const shortId = id.length > 22 ? `${id.slice(0, 12)}…${id.slice(-6)}` : id;
    return (
      <tr key={id} data-testid={`replica-row-${id}`}>
        <td>
          {S.uiBtn(null, shortId, () => p.onOpenWorkload(id), "text", { cls: "monospace", title: id })}
          {rep.is_surge && <span className="inf-surge-tag">surge</span>}
        </td>
        <td>{S.badge(rep.state, REPLICA_META[rep.state][0])}</td>
        <td className="monospace">
          <div>{rep.zone ?? "—"}</div>
          <small className="muted">{rep.endpoint_url ?? "pending endpoint"}</small>
        </td>
        <td className="monospace tabular">
          {tm.running_requests} / {tm.waiting_requests}
        </td>
        <td className="monospace tabular">
          <div>{S.fmtPct(tm.engine_cache_hit_rate)} hit</div>
          <small className="muted">KV {S.fmtPct(tm.kv_cache_utilization)}</small>
        </td>
        <td className="monospace tabular">{tm.tokens_per_second != null ? tm.tokens_per_second.toFixed(1) : "—"}</td>
        <td>
          {n ? (
            <div className="inf-warn-cell">
              {S.ico(Ic.AlertTriangle)}
              <span>
                {n.kind}
                {n.notice_window_s != null ? ` (${n.notice_window_s}s)` : ""}
              </span>
              {rep.replaced_by_replica_id && <small className="muted monospace">→ {rep.replaced_by_replica_id}</small>}
            </div>
          ) : (
            S.DASH
          )}
        </td>
        {canManage && (
          <td className="nowrap">
            {drainable
              ? S.uiBtn(
                  null,
                  "Drain & Replace",
                  () =>
                    exec(
                      `drain:${id}`,
                      () => p.onDrainReplica(dep.id, id, "operator requested drain & replace from dashboard"),
                      `Draining and replacing replica ${id}`,
                      "Unable to drain replica",
                    ),
                  "secondary",
                  st.busyKey === `drain:${id}`,
                )
              : S.DASH}
          </td>
        )}
      </tr>
    );
  };
  const scaleFld = (k: "desired" | "min" | "max", label: string, min = 0) =>
    S.inp(label, scaleForm![k], (v) => patchSt({ modal: { ...scaleForm!, [k]: v } }), {
      type: "number",
      min,
      max: 256,
    });

  return (
    <div className="page-stack">
      <section className="panel inf-detail-header">
        <div className="inf-detail-title-row">
          <div className="inf-detail-left">
            <div className="inf-breadcrumb">
              {S.uiBtn(Ic.ArrowLeft, "Inference", p.onBack, "text")}
              <span className="inf-spec-sep" aria-hidden="true">
                /
              </span>
              <span className="monospace">{dep.slug}</span>
              <span className="inf-spec-sep" aria-hidden="true">
                ·
              </span>
              <span className="monospace">
                {dep.org_id}/{dep.project_id}
              </span>
            </div>
            <div className="inf-detail-heading">
              <h2>{dep.name}</h2>
              {S.badge(dep.state, DEPLOY_TONE[dep.state] ?? "cancelled")}
            </div>
            <div className="inf-detail-sub monospace">
              {ep.model} · {ep.engine} · {cp.shape} {cp.capacity_class}
              {cp.spot_strict ? " strict" : ""}
              {cp.zones.length > 0 ? ` · ${cp.zones.join(", ")}` : ""} · rev {dep.revision}
            </div>
          </div>
          <div className="inf-topbar-actions">
            {S.uiBtn(Ic.Terminal, "Playground", () => patchSt({ modal: "playground" }), "primary")}
            {canManage && (
              <>
                {S.uiBtn(Ic.SlidersHorizontal, "Scale", () =>
                  patchSt({
                    modal: {
                      desired: String(dep.desired_replicas),
                      min: String(ap.min_replicas),
                      max: String(ap.max_replicas),
                    },
                  }),
                )}
                {S.uiBtn(
                  dep.state === "paused" ? Ic.Play : Ic.Pause,
                  dep.state === "paused" ? "Resume" : "Pause",
                  () =>
                    exec(
                      "pause",
                      () => (dep.state === "paused" ? p.onResume(dep.id) : p.onPause(dep.id)),
                      `${dep.state === "paused" ? "Resumed" : "Paused"} ${dep.slug}`,
                      "Unable to toggle pause state",
                    ),
                  "secondary",
                  st.busyKey === "pause",
                )}
                {S.uiBtn(Ic.Pencil, "Edit", () => {
                  void p
                    .loadShapes()
                    .then(setSt("shapes"))
                    .catch(() => {});
                  patchSt({ modal: "edit" });
                })}
                {S.uiBtn(Ic.Trash2, "Delete", () => openConfirm("delete"), "danger")}
              </>
            )}
          </div>
        </div>
      </section>
      {S.errCard(error, "Inference fleet error")}
      {st.rotated && <CopyOnce label="New Shared API Key" value={st.rotated} />}
      <section className="panel inf-endpoint-banner">
        <div className="inf-endpoint-col">
          <div className="inf-field-label">Unified Router (OpenAI &amp; Anthropic)</div>
          <div className="inf-copy-row">
            <code className="monospace" data-testid="unified-endpoint-url">
              {unifiedUrl}
            </code>
            {S.uiBtn(
              Ic.Copy,
              copiedId === "unified" ? "Copied" : "Copy",
              () => copy("unified", unifiedUrl, "Copied unified endpoint"),
              "text",
            )}
          </div>
          <div className="inf-copy-row inf-copy-sub">
            <span className="monospace">Scoped: {scopedUrl}</span>
            {S.uiBtn(Ic.Copy, "Copy", () => copy("scoped", scopedUrl, "Copied scoped endpoint"), "text")}
          </div>
        </div>
        <div className="inf-endpoint-col">
          <div className="inf-field-label">{S.ico(Ic.KeyRound, 11)} Shared Fleet API Key</div>
          <div className="inf-copy-row">
            <code className="monospace" data-testid="api-key-display">
              {st.revealed ?? dep.api_key_prefix}
            </code>
            {canManage && (
              <>
                {S.uiBtn(
                  Ic.Eye,
                  st.revealed ? "Refresh" : "Reveal",
                  () =>
                    exec(
                      "reveal",
                      async () => patchSt({ revealed: (await p.onRevealKey(dep.id)).api_key }),
                      "API key revealed (logged in audit trail)",
                      "Unable to reveal deployment API key",
                      false,
                    ),
                  "text",
                  st.busyKey === "reveal",
                )}
                {st.revealed && S.uiBtn(Ic.Copy, "Copy", () => copy("apikey", st.revealed!, "Copied API key"), "text")}
                {S.uiBtn(Ic.RefreshCw, "Rotate", () => openConfirm("rotate"), "text")}
              </>
            )}
          </div>
          <div className="inf-copy-sub">Rotated {formatDateTime(dep.api_key_rotated_at)}</div>
        </div>
      </section>
      <section className="metric-grid" aria-label="Deployment telemetry summary">
        <div data-testid="kpi-replicas">
          <MetricCard
            label="Ready Replicas"
            value={`${sm.ready_replicas} / ${dep.desired_replicas}`}
            delta={booting > 0 ? `${booting} booting` : "steady"}
            deltaTone={booting > 0 ? "warning" : "positive"}
            detail={`min ${ap.min_replicas} · max ${ap.max_replicas} · ${sm.preemption_warn_replicas} warn · ${sm.draining_replicas} drain`}
            tone={sm.ready_replicas > 0 ? "positive" : "warning"}
          />
        </div>
        {extraKpis.map((item) => (
          <MetricCard key={item.label} {...item} />
        ))}
      </section>
      <S.RegionPanel
        testId="inference-telemetry-history"
        title="Live Telemetry History"
        subtitle={`Hover any chart for exact timestamped values (${telemetry.length} rolling samples · 5s refresh)`}
      >
        <div className="inf-charts-grid">
          {sparkSpecs.map((spec) => (
            <TelemetrySparkCard key={spec[0]} spec={spec} points={telemetry} />
          ))}
        </div>
      </S.RegionPanel>
      <S.RegionPanel
        testId="inference-specs-section"
        title="Deployment Specs & Policies"
        subtitle={`${dep.org_id}/${dep.project_id} · rev ${dep.revision}`}
      >
        <dl className="inf-specs-grid">
          {specCells.map(([label, val, meta, metaCls, metaTitle]) => (
            <div key={label} className="inf-spec-cell">
              <dt>{label}</dt>
              <dd className="monospace">{val}</dd>
              <span className={metaCls ?? "inf-spec-meta"} title={metaTitle}>
                {meta}
              </span>
            </div>
          ))}
        </dl>
      </S.RegionPanel>
      <Panel
        className="data-panel"
        title={S.pressTabs("Deployment sections", st.tab, setSt("tab"), tabs)}
        actions={
          st.tab === "replicas" &&
          terminatedCount > 0 &&
          S.uiBtn(
            null,
            `${st.showTerminated ? "Hide" : "Show"} ${terminatedCount} terminated`,
            () => patchSt({ showTerminated: !st.showTerminated }),
            "text",
          )
        }
      >
        {st.tab === "replicas" ? (
          S.emptyOr(
            visibleReplicas,
            "No active replicas provisioned yet",
            dep.state === "scaled_to_zero"
              ? "This fleet is scaled to zero and will wake automatically on the first request."
              : "Eyvan's inference controller is provisioning Spot replicas across your configured zones.",
            (list) => (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      {[...REP_HEADERS, ...(canManage ? ["Action"] : [])].map((h) => (
                        <th key={h}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>{list.map(renderReplica)}</tbody>
                </table>
              </div>
            ),
          )
        ) : st.tab === "decisions" ? (
          S.table(
            decisions,
            DECISION_COLS,
            (d) => String(d.sequence),
            "No scaling or preemption decisions yet",
            "Every scale-out, scale-in, scale-to-zero, proactive preemption replacement, and drain decision is recorded here.",
          )
        ) : (
          <div className="page-stack">
            <div className="inf-fieldset">
              <div className="inf-field-label">Compilation Cache &amp; OS Environment Flags</div>
              <small className="muted">
                Compilation Cache URI:{" "}
                <code className="mono">{ep.compilation_cache_uri ?? "(none — uses env or EasyDeL auto-cache)"}</code>
                {ep.workflow_id && (
                  <>
                    {" · Linked Workflow: "}
                    <code className="mono">
                      {ep.workflow_id}
                      {ep.workflow_version ? `@v${ep.workflow_version}` : ""}
                    </code>
                  </>
                )}
              </small>
              {envEntries.length === 0 ? (
                <p className="muted">
                  No custom OS environment flags configured. Click Edit to add JAX/eJKernel CC or XLA flags.
                </p>
              ) : (
                S.table(envEntries, ENV_COLS, ([k]) => k)
              )}
            </div>
            {ep.elarge_config && (
              <div className="inf-fieldset">
                <div className="inf-field-label">EasyDeL eLarge Config (YAML)</div>
                <pre className="inf-code-block">{serializeYaml(ep.elarge_config)}</pre>
              </div>
            )}
          </div>
        )}
      </Panel>
      <ModalShell
        open={scaleForm !== null}
        title={`Scale ${dep.slug}`}
        onClose={() => patchSt({ modal: null })}
        busy={st.busyKey === "scale"}
        className="modal modal-narrow"
        closeLabel="Close scale dialog"
        footer={
          <>
            {S.uiBtn(null, "Cancel", () => patchSt({ modal: null }))}
            {S.uiBtn(null, "Apply Scale", submitScale, "primary", st.busyKey === "scale")}
          </>
        }
      >
        {scaleForm && (
          <form
            className="inf-form"
            onSubmit={(e) => {
              e.preventDefault();
              submitScale();
            }}
          >
            {scaleFld("desired", "Desired Replicas")}
            <div className="inf-grid-2">
              {scaleFld("min", "Min Replicas")}
              {scaleFld("max", "Max Replicas", 1)}
            </div>
          </form>
        )}
      </ModalShell>
      <InferenceDeploymentDrawer
        open={st.modal === "edit"}
        editing={dep}
        shapes={st.shapes}
        onClose={() => patchSt({ modal: null })}
        onCreate={async () => {}}
        onUpdate={async (id, patch) => {
          await p.onUpdate(id, patch);
          p.onNotify?.(`Updated ${dep.slug}`);
          detailRes.reload();
        }}
      />
      <InferencePlaygroundDrawer
        open={st.modal === "playground"}
        deployment={dep}
        revealedApiKey={st.revealed}
        onClose={() => patchSt({ modal: null })}
      />
      <ConfirmDialog
        open={st.modal === "rotate" || st.modal === "delete"}
        title={isDelete ? `Delete ${dep.slug}` : `Rotate API key for ${dep.slug}`}
        consequence={
          isDelete
            ? `This cancels all active replicas and permanently deletes managed inference deployment "${dep.slug}".`
            : "The previous shared API key stops authenticating immediately at /inference/v1. New replicas receive the rotated key automatically."
        }
        confirmLabel={isDelete ? "Delete Fleet" : "Rotate Shared Key"}
        confirmPhrase={isDelete ? dep.slug : undefined}
        busy={st.busyKey === st.modal}
        error={confirmAct.error}
        onCancel={() => patchSt({ modal: null })}
        onConfirm={runConfirm}
      />
    </div>
  );
}
