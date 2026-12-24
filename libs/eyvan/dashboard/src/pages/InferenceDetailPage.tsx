// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import "../styles/evals-inference.css";
import * as Ic from "lucide-react";
import { useLayoutEffect, useMemo, useRef, useState } from "react";

import { ActionMenu } from "../components/ActionMenu";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { serializeYaml } from "../components/easydel/yamlSync";
import { InferenceDeploymentDrawer } from "../components/InferenceDeploymentDrawer";
import { unwrapElarge, yamlFields } from "../components/inferenceDeploymentForm";
import { InferenceLifecycleApproval, type LifecycleAccess } from "../components/InferenceLifecycleApproval";
import { InferencePlaygroundDrawer } from "../components/InferencePlaygroundDrawer";
import * as S from "../components/ui";
import { formatDateTime, formatMesh } from "../lib/format";
import { eventLabel } from "../lib/status";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import { capacityLabel, CopyValue, deploymentBadge, fmtCtx, Pairs, type PairItem } from "./InferencePage";

export interface InferenceDetailPageProps {
  deploymentId: string;
  approvalAccess?: LifecycleAccess;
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
const fmtInt = (v: number) => `${Math.round(v)}`;
const fmtClock = (iso?: string) => {
  const dt = iso ? new Date(iso) : null;
  return dt && !Number.isNaN(dt.getTime())
    ? dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
    : "";
};
/** [title, unit, stroke CSS var, extract, format, ceiling, reference line, stepped] */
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
  ["seq", "#", (d) => d.sequence, "numeric"],
  ["time", "Time", (d) => formatDateTime(d.decided_at)],
  ["kind", "Decision", (d) => eventLabel(d.kind)],
  ["reps", "Replicas", (d) => `${d.from_replicas} → ${d.to_replicas}`, "tabular"],
  [
    "rep",
    "Replica",
    (d) => (
      <span className="mono">
        {d.replica_id ?? "-"}
        {d.replacement_replica_id ? ` → ${d.replacement_replica_id}` : ""}
      </span>
    ),
  ],
  ["reason", "Reason", (d) => d.reason],
]);
const ENV_COLS = S.cols<[string, string]>([
  ["k", "Variable", ([k]) => <span className="mono">{k}</span>],
  ["v", "Value", ([, v]) => <span className="mono">{v}</span>],
]);

function TelemetryChart({ spec, points }: { spec: SparkSpec; points: T.InferenceTelemetryPoint[] }) {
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
    const yFn = (v: number) => 96 - (v / span) * 88;
    const xFn = (i: number) => 6 + (arr.length <= 1 ? 0.5 : i / (arr.length - 1)) * 348;
    const l =
      arr.length >= 2
        ? arr
            .map(([v], i) => {
              const x = xFn(i).toFixed(1);
              const y = yFn(v).toFixed(1);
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
    <figure className="ei-chart">
      <figcaption className="ei-chart-head">
        <span className="ei-chart-title">{title}</span>
        <strong className="ei-chart-value tabular">{active ? `${fmt(active[0])}${suf}` : "-"}</strong>
        {idx !== null && active && <span className="ei-sub tabular">{fmtClock(active[1])}</span>}
      </figcaption>
      {pts.length === 0 ? (
        <div className="ei-chart-empty">Waiting for the first telemetry sample.</div>
      ) : (
        <svg
          className="ei-chart-svg"
          viewBox="0 0 360 104"
          role="img"
          aria-label={`${title} telemetry history`}
          preserveAspectRatio="none"
          onMouseMove={onMove}
          onMouseLeave={() => setHoverIdx(null)}
        >
          {GRID_Y.map((y) => (
            <line key={y} x1={6} x2={354} y1={y} y2={y} stroke="var(--border-subtle)" strokeWidth={1} {...NS} />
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
      <div className="ei-chart-foot ei-sub tabular">
        <span>{pts.length ? fmtClock(pts[0][1]) : ""}</span>
        <span>{peak !== null ? `Peak ${fmt(peak)}${suf}` : "No samples"}</span>
        <span>{pts.length ? fmtClock(pts[pts.length - 1][1]) : ""}</span>
      </div>
    </figure>
  );
}

export function InferenceDetailPage(p: InferenceDetailPageProps) {
  const {
    data: detail,
    loading,
    errorMessage,
    reload,
  } = S.useQuery((sig) => p.loadDetail(p.deploymentId, sig), [p.deploymentId, p.loadDetail], {
    pollMs: 5000,
  });
  if (loading && !detail) return <S.LoadingState label="Loading inference deployment" />;
  if (!detail || detail.deployment.id !== p.deploymentId) {
    return (
      <div className="page-stack">
        {S.uiBtn(Ic.ArrowLeft, "Back to inference", p.onBack, "sm")}
        {S.errCard(errorMessage ?? "Deployment not found", "Inference deployment unavailable")}
      </div>
    );
  }
  // Keep the poll alive, but discard keys, dialogs and playground state on a
  // management transition, even if access is restored before a reply arrives.
  const { org_id, project_id, id } = detail.deployment;
  const a = p.approvalAccess;
  return (
    <DeploymentView
      key={JSON.stringify([org_id, project_id, id, detail.can_manage, a?.subject, a?.orgId, a?.projectId])}
      {...p}
      detail={detail}
      loadError={errorMessage}
      reload={reload}
    />
  );
}

type ConfirmKind = "rotate" | "pause" | "delete";

function DeploymentView(
  p: InferenceDetailPageProps & {
    detail: T.InferenceDeploymentDetailResponse;
    loadError: string | null;
    reload: () => void;
  },
) {
  const { detail } = p;
  const active = useRef(true);
  useLayoutEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);
  const [st, patchSt, setSt] = S.useForm({
    tab: "replicas" as "replicas" | "decisions" | "config",
    showTerminated: false,
    busyKey: null as string | null,
    revealed: null as string | null,
    rotated: null as string | null,
    modal: null as null | "edit" | "playground" | ConfirmKind | { desired: string; min: string; max: string },
  });
  const [, copy] = S.useCopied(p.onNotify);
  const pageAct = useAsyncAction();
  const confirmAct = useAsyncAction();
  const error = p.loadError ?? pageAct.error;
  const { visibleReplicas, terminatedCount } = useMemo(() => {
    const sorted = [...detail.replicas].sort((a, b) => REPLICA_META[a.state][1] - REPLICA_META[b.state][1]);
    const active = sorted.filter((r) => r.state !== "terminated");
    return { visibleReplicas: st.showTerminated ? sorted : active, terminatedCount: sorted.length - active.length };
  }, [detail, st.showTerminated]);

  const { deployment: dep, summary: sm, replicas, decisions, can_manage: canManage } = detail;
  const direct = canManage && dep.reviewed_hourly_limit == null;
  const { engine_spec: ep, capacity_policy: cp, autoscale_policy: ap, drain_policy: dp, router_policy: rp } = dep;
  const telemetry = detail.telemetry_history ?? [];
  const innerE = unwrapElarge(ep.elarge_config);
  const { axis_dims: axisDims, axis_names: axisNames } = S.asMap(innerE.sharding);
  // The eLarge config wins over the stored engine fields when a replica starts.
  const yaml = yamlFields(ep.elarge_config);
  const bv = S.asMap(S.asMap(innerE.base_config).values);
  const kernelMeta = [bv.attn_mechanism, bv.moe_method].filter((v): v is string => typeof v === "string").join(", ");
  const origin = typeof window !== "undefined" ? window.location.origin : "http://localhost:8080";
  const unifiedUrl = `${origin}${detail.unified_endpoint_path}`;
  const scopedUrl = `${origin}${detail.deployment_endpoint_path}`;
  const envEntries = Object.entries(ep.environment);
  const booting = sm.warming_replicas + sm.provisioning_replicas;
  const scaleForm = direct && st.modal && typeof st.modal === "object" ? st.modal : null;
  const capLabel = capacityLabel(cp);
  const exec = (key: string, fn: () => Promise<unknown>, ok: string, err: string, reload = true, act = pageAct) => {
    patchSt({ busyKey: key });
    void act
      .run(async () => {
        await fn();
        if (!active.current) return;
        p.onNotify?.(ok);
        if (reload) p.reload();
      }, err)
      .finally(() => patchSt({ busyKey: null }));
  };
  const openConfirm = (kind: ConfirmKind) => {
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
  const confirms = {
    rotate: {
      title: `Rotate API key for ${dep.slug}`,
      consequence:
        "The current key stops working at /inference/v1 immediately. New replicas get the new key automatically.",
      confirmLabel: "Rotate key",
      onConfirm: () =>
        exec(
          "rotate",
          async () => {
            const { api_key } = await p.onRotateKey(dep.id);
            if (active.current) patchSt({ revealed: api_key, rotated: api_key, modal: null });
          },
          "Rotated the deployment API key",
          "Key rotation failed",
          true,
          confirmAct,
        ),
    },
    pause: {
      title: `Pause ${dep.slug}`,
      consequence: `New requests stop and every replica drains. Requests still running after ${dp.drain_timeout_s} seconds may be interrupted. Resume it to serve again.`,
      confirmLabel: "Pause deployment",
      onConfirm: () =>
        exec(
          "pause",
          async () => {
            await p.onPause(dep.id);
            patchSt({ modal: null });
          },
          `Paused ${dep.slug}`,
          "Could not pause the deployment",
          true,
          confirmAct,
        ),
    },
    delete: {
      title: `Delete ${dep.slug}`,
      consequence: `This stops every replica and permanently deletes the deployment "${dep.slug}".`,
      confirmLabel: "Delete deployment",
      confirmPhrase: dep.slug,
      onConfirm: () =>
        exec(
          "delete",
          async () => {
            await p.onDelete(dep.id);
            patchSt({ modal: null });
            p.onBack();
          },
          `Deleted ${dep.slug}`,
          "Delete failed",
          false,
          confirmAct,
        ),
    },
  };
  const confirm =
    st.modal === "rotate"
      ? canManage && confirms.rotate
      : (st.modal === "pause" || st.modal === "delete") && direct && confirms[st.modal];

  const sparkSpecs: SparkSpec[] = [
    ["Throughput", "tok/s", "--accent", (pt) => pt.total_tokens_per_second, (v) => v.toFixed(1)],
    ["Mean TTFT", "ms", "--info", (pt) => pt.mean_ttft_ms, fmtInt],
    [
      "Prefix cache hit",
      "%",
      "--success",
      (pt) => (pt.mean_prefix_hit_rate != null ? pt.mean_prefix_hit_rate * 100 : null),
      fmtInt,
      100,
    ],
    [
      "Ready replicas",
      `/ ${dep.desired_replicas}`,
      "--warning",
      (pt) => pt.ready_replicas,
      fmtInt,
      Math.max(1, dep.desired_replicas),
      dep.desired_replicas,
      true,
    ],
  ];
  const specItems: PairItem[] = [
    ["Model", <span className="mono">{ep.model}</span>],
    ep.served_model_name && ["Served as", <span className="mono">{ep.served_model_name}</span>],
    ["Engine", `${ep.engine}, ${ep.dtype}, port ${ep.port}`],
    ["Context", `${fmtCtx(yaml.maxModelLen ? Number(yaml.maxModelLen) : ep.max_model_len)} tokens`],
    ["Max sequences", String(yaml.maxNumSeqs ?? ep.max_num_seqs ?? "Auto")],
    ["Batch tokens", String(ep.max_num_batched_tokens ?? "Auto")],
    ["HBM utilization", S.pct(yaml.hbmUtilization ? Number(yaml.hbmUtilization) : ep.hbm_utilization)],
    ["Prefix caching", ep.enable_prefix_caching ? "On" : "Off"],
    [
      "Sharding",
      Array.isArray(axisDims)
        ? formatMesh(axisDims, axisNames)
        : ep.tensor_parallel_size
          ? `Tensor parallel ${ep.tensor_parallel_size}`
          : "Auto",
    ],
    ["Kernels", kernelMeta || "Default"],
    ["Reasoning parser", yaml.reasoningParser ?? ep.reasoning_parser ?? "None"],
    ["Tool parser", yaml.toolParser ?? ep.tool_parser ?? "None"],
    ["Hardware", `${cp.shape}, ${capLabel}`],
    ["Zones", cp.zones.length > 0 ? cp.zones.join(", ") : "All matching zones"],
    ["Autoscale", `Min ${ap.min_replicas}, target ${dep.desired_replicas}, max ${ap.max_replicas}`],
    [
      "Spot drain",
      `${Math.round(dp.soft_overlap_fraction * 100)}% overlap, up to ${dp.max_soft_overlap_s}s, surge +${dp.max_surge_replicas}`,
    ],
    ["Compilation cache", <span className="mono">{ep.compilation_cache_uri ?? "Automatic"}</span>],
    ["Revision", String(dep.revision)],
  ];
  const tabs: ReadonlyArray<readonly ["replicas" | "decisions" | "config", string]> = [
    ["replicas", `Replicas (${replicas.length - terminatedCount})`],
    ["decisions", `Audit decisions (${decisions.length})`],
    ["config", `eLarge config and environment (${envEntries.length})`],
  ];
  const replicaCols = S.cols<T.InferenceReplicaRecord>([
    [
      "id",
      "Replica",
      (rep) => {
        const id = rep.replica_id;
        const shortId = id.length > 22 ? `${id.slice(0, 12)}…${id.slice(-6)}` : id;
        return (
          <span className="ei-cell-stack">
            {S.uiBtn(null, shortId, () => p.onOpenWorkload(id), "text", { cls: "mono", title: id })}
            {rep.is_surge && <span className="ei-sub">Surge replica</span>}
          </span>
        );
      },
    ],
    ["state", "State", (rep) => S.statusPill(REPLICA_META[rep.state][0], eventLabel(rep.state))],
    [
      "zone",
      "Zone",
      (rep) => (
        <span className="ei-cell-stack">
          <span>{rep.zone ?? "-"}</span>
          <span className="ei-sub mono">{rep.endpoint_url ?? "No endpoint yet"}</span>
        </span>
      ),
    ],
    ["active", "Running / queued", ({ telemetry: tm }) => `${tm.running_requests} / ${tm.waiting_requests}`, "tabular"],
    [
      "cache",
      "Cache",
      ({ telemetry: tm }) => (
        <span className="ei-cell-stack tabular">
          <span>{S.pct(tm.engine_cache_hit_rate)} hit</span>
          <span className="ei-sub">KV {S.pct(tm.kv_cache_utilization)}</span>
        </span>
      ),
    ],
    [
      "tps",
      "Tok/s",
      ({ telemetry: tm }) => (tm.tokens_per_second != null ? tm.tokens_per_second.toFixed(1) : "-"),
      "numeric",
    ],
    [
      "notice",
      "Notice",
      (rep) => {
        const n = rep.interruption_notice;
        return n ? (
          <span className="ei-cell-stack ei-warn">
            <span>
              {S.ico(Ic.AlertTriangle)} {n.kind}
              {n.notice_window_s != null ? ` (${n.notice_window_s}s)` : ""}
            </span>
            {rep.replaced_by_replica_id && (
              <span className="ei-sub mono">Replaced by {rep.replaced_by_replica_id}</span>
            )}
          </span>
        ) : (
          S.DASH
        );
      },
    ],
    direct && [
      "action",
      <span className="sr-only">Actions</span>,
      (rep) =>
        !["draining", "replacing", "terminated"].includes(rep.state)
          ? S.uiBtn(
              null,
              "Drain and replace",
              () =>
                exec(
                  `drain:${rep.replica_id}`,
                  () => p.onDrainReplica(dep.id, rep.replica_id, "operator requested drain & replace from dashboard"),
                  `Draining and replacing replica ${rep.replica_id}`,
                  "Could not drain the replica",
                ),
              "sm",
              st.busyKey === `drain:${rep.replica_id}`,
            )
          : S.DASH,
      "ei-col-actions",
    ],
  ]);
  const scaleFld = (k: "desired" | "min" | "max", label: string, min = 0) =>
    S.inp(label, scaleForm![k], (v) => patchSt({ modal: { ...scaleForm!, [k]: v } }), {
      type: "number",
      min,
      max: 256,
    });
  const tableOpts = { cls: "ei-table ei-stack", rawCls: true, wrapCls: "ei-table-wrap ei-stack-wrap" };

  return (
    <div className="page-stack ei-page">
      <header className="ei-detail-head">
        {S.uiBtn(Ic.ArrowLeft, "Inference", p.onBack, "text", { aria: "Back to inference" })}
        <div className="ei-detail-title">
          <div className="ei-title-row">
            <h1>{dep.name}</h1>
            {deploymentBadge(dep.state, true)}
          </div>
          <Pairs
            inline
            items={[
              ["Model", <span className="mono">{ep.served_model_name || ep.model}</span>],
              ["Hardware", `${cp.shape}, ${capLabel}`],
              ["Project", `${dep.org_id}/${dep.project_id}`],
              ["Owner", dep.owner],
            ]}
          />
        </div>
        <div className="ei-actions">
          {S.uiBtn(Ic.Terminal, "Open playground", () => patchSt({ modal: "playground" }), "primary")}
          {direct && (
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
              {S.uiBtn(Ic.Pencil, "Edit", () => patchSt({ modal: "edit" }))}
              <ActionMenu
                label="More actions"
                disabled={st.busyKey === "resume"}
                items={[
                  dep.state === "paused"
                    ? {
                        label: "Resume",
                        icon: Ic.Play,
                        onSelect: () =>
                          exec(
                            "resume",
                            () => p.onResume(dep.id),
                            `Resumed ${dep.slug}`,
                            "Could not resume the deployment",
                          ),
                      }
                    : { label: "Pause", icon: Ic.Pause, onSelect: () => openConfirm("pause") },
                  { label: "Delete", icon: Ic.Trash2, danger: true, onSelect: () => openConfirm("delete") },
                ]}
              />
            </>
          )}
          {canManage && dep.reviewed_hourly_limit != null && dep.id === p.deploymentId && p.approvalAccess && (
            <InferenceLifecycleApproval access={p.approvalAccess} detail={detail} />
          )}
        </div>
      </header>
      {S.errCard(error, "Inference deployment error")}
      {st.rotated && <S.CopyOnce label="New API key" value={st.rotated} />}

      <section className="panel ei-panel ei-access" aria-label="Endpoints and API key">
        <div className="ei-access-row">
          <span className="ei-k">Unified router</span>
          <CopyValue
            value={unifiedUrl}
            notify="Copied the unified router URL"
            onNotify={p.onNotify}
            testId="unified-endpoint-url"
          />
          <span className="ei-sub">OpenAI and Anthropic compatible</span>
        </div>
        <div className="ei-access-row">
          <span className="ei-k">This deployment</span>
          <CopyValue value={scopedUrl} notify="Copied the deployment URL" onNotify={p.onNotify} />
        </div>
        <div className="ei-access-row">
          <span className="ei-k">API key</span>
          <code className="mono" data-testid="api-key-display">
            {st.revealed ?? dep.api_key_prefix}
          </code>
          {canManage && (
            <span className="ei-actions">
              {S.uiBtn(
                Ic.Eye,
                st.revealed ? "Refresh" : "Reveal",
                () =>
                  exec(
                    "reveal",
                    async () => {
                      const { api_key } = await p.onRevealKey(dep.id);
                      if (active.current) patchSt({ revealed: api_key });
                    },
                    "API key revealed. The reveal is recorded in the audit log.",
                    "Could not reveal the API key",
                    false,
                  ),
                "text",
                st.busyKey === "reveal",
              )}
              {st.revealed && S.uiBtn(Ic.Copy, "Copy", () => copy("apikey", st.revealed!, "Copied API key"), "text")}
              {S.uiBtn(Ic.RefreshCw, "Rotate", () => openConfirm("rotate"), "text")}
            </span>
          )}
          <span className="ei-sub">Rotated {formatDateTime(dep.api_key_rotated_at)}</span>
        </div>
      </section>

      <S.Panel
        className="ei-panel"
        testId="inference-telemetry-history"
        title="Live telemetry"
        subtitle={`${S.plural(telemetry.length, "sample")}, refreshed every 5 seconds. Hover a chart for exact values.`}
      >
        <div className="ei-panel-strip ei-kpis" aria-label="Deployment telemetry summary">
          <div data-testid="kpi-replicas">
            <Pairs
              inline
              items={[
                ["Ready replicas", `${sm.ready_replicas} / ${dep.desired_replicas}`],
                ["Range", `min ${ap.min_replicas}, max ${ap.max_replicas}`],
                booting > 0 && ["Starting", String(booting)],
                sm.preemption_warn_replicas > 0 && [
                  "Preemption warnings",
                  <span className="ei-warn">{sm.preemption_warn_replicas}</span>,
                ],
                sm.draining_replicas > 0 && ["Draining", String(sm.draining_replicas)],
              ]}
            />
          </div>
          <Pairs
            inline
            items={[
              ["Throughput", `${sm.total_tokens_per_second.toFixed(1)} tok/s`],
              ["Running / queued", `${sm.total_running_requests} / ${sm.total_waiting_requests}`],
              ["Prefix cache hit", S.pct(sm.mean_prefix_hit_rate)],
              sm.mean_ttft_ms != null && ["Mean TTFT", `${Math.round(sm.mean_ttft_ms)} ms`],
              [
                "Mean KV cache",
                <span
                  className={
                    sm.mean_kv_utilization != null && sm.mean_kv_utilization >= rp.kv_soft_limit ? "ei-warn" : undefined
                  }
                >
                  {S.pct(sm.mean_kv_utilization)} of {S.pct(rp.kv_soft_limit)} soft limit
                </span>,
              ],
            ]}
          />
        </div>
        <div className="ei-charts">
          {sparkSpecs.map((spec) => (
            <TelemetryChart key={spec[0]} spec={spec} points={telemetry} />
          ))}
        </div>
      </S.Panel>

      <S.Panel
        className="ei-panel ei-tabs-panel"
        title={S.segmented("Deployment sections", st.tab, setSt("tab"), tabs)}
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
          S.tbl(visibleReplicas, replicaCols, (rep) => rep.replica_id, {
            ...tableOpts,
            rowTestId: (rep) => `replica-row-${rep.replica_id}`,
            empty: [
              "No replicas yet",
              dep.state === "scaled_to_zero"
                ? "This deployment is scaled to zero. It starts a replica on the first request."
                : "Eyvan is provisioning replicas across the configured zones.",
            ],
          })
        ) : st.tab === "decisions" ? (
          S.tbl(decisions, DECISION_COLS, (d) => String(d.sequence), {
            ...tableOpts,
            empty: [
              "No scaling or preemption decisions yet",
              "Scale-outs, scale-ins, preemption replacements and drains are recorded here.",
            ],
          })
        ) : (
          <div className="ei-config">
            <Pairs
              inline
              items={[
                ["Compilation cache", <span className="mono">{ep.compilation_cache_uri ?? "Automatic"}</span>],
                ep.workflow_id && [
                  "Linked workflow",
                  <span className="mono">
                    {ep.workflow_id}
                    {ep.workflow_version ? `@v${ep.workflow_version}` : ""}
                  </span>,
                ],
              ]}
            />
            <h3 className="ei-subhead">Environment variables</h3>
            {envEntries.length === 0 ? (
              <p className="ei-note">No environment variables set. Use Edit to add JAX, eJKernel or XLA flags.</p>
            ) : (
              S.tbl(envEntries, ENV_COLS, ([k]) => k, tableOpts)
            )}
            {ep.elarge_config && (
              <>
                <h3 className="ei-subhead">EasyDeL eLarge config (YAML)</h3>
                <pre className="ei-code mono">{serializeYaml(ep.elarge_config)}</pre>
              </>
            )}
          </div>
        )}
      </S.Panel>

      <S.Panel className="ei-panel" testId="inference-specs-section" title="Deployment specs">
        <Pairs cls="ei-spec-grid" items={specItems} />
      </S.Panel>

      <S.ModalShell
        open={scaleForm !== null}
        title={`Scale ${dep.slug}`}
        onClose={() => patchSt({ modal: null })}
        busy={st.busyKey === "scale"}
        className="modal modal-narrow"
        closeLabel="Close scale dialog"
        footer={
          <>
            {S.uiBtn(null, "Cancel", () => patchSt({ modal: null }))}
            {S.uiBtn(null, "Apply scale", submitScale, "primary", st.busyKey === "scale")}
          </>
        }
      >
        {scaleForm && (
          <form
            className="ei-form"
            onSubmit={(e) => {
              e.preventDefault();
              submitScale();
            }}
          >
            {scaleFld("desired", "Desired replicas")}
            <div className="ei-pair-row">
              {scaleFld("min", "Minimum replicas")}
              {scaleFld("max", "Maximum replicas", 1)}
            </div>
          </form>
        )}
      </S.ModalShell>
      <InferenceDeploymentDrawer
        open={direct && st.modal === "edit"}
        editing={dep}
        loadShapes={p.loadShapes}
        onClose={() => patchSt({ modal: null })}
        onCreate={async () => {}}
        onUpdate={async (id, patch) => {
          await p.onUpdate(id, patch);
          p.onNotify?.(`Updated ${dep.slug}`);
          p.reload();
        }}
      />
      <InferencePlaygroundDrawer
        open={st.modal === "playground"}
        deployment={dep}
        revealedApiKey={st.revealed}
        onClose={() => patchSt({ modal: null })}
      />
      {confirm && (
        <ConfirmDialog
          open
          {...confirm}
          busy={st.busyKey === st.modal}
          error={confirmAct.error}
          onCancel={() => patchSt({ modal: null })}
        />
      )}
    </div>
  );
}
