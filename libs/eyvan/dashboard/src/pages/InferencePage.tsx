// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useMemo } from "react";

import { workloadStatus } from "../api/client";
import { InferenceApproval, type InferenceApprovalAccess } from "../components/InferenceApproval";
import {
  InferenceDeploymentDrawer,
  type InferenceDeploymentDraftPrefill,
} from "../components/InferenceDeploymentDrawer";
import * as S from "../components/ui";
import { WorkflowRerunDrawer } from "../components/WorkflowRerunDrawer";
import { formatDateTime } from "../lib/format";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";
import { WorkflowVisibilityPill } from "./WorkflowsPage";

export interface AttachEvalsTarget {
  inferenceWorkflowId?: string;
  endpointUrl?: string;
  servedModel?: string;
}

export interface InferencePageProps {
  workloads: T.WorkloadSummary[];
  loadWorkflows: (options: T.WorkflowListOptions, signal: AbortSignal) => Promise<T.WorkflowListResponse>;
  loadWorkflowDetail: (workflowId: string, signal?: AbortSignal) => Promise<T.WorkflowDetailResponse>;
  loadWorkflowRevisions?: (workflowId: string, signal?: AbortSignal) => Promise<T.WorkflowRevisionsResponse>;
  loadWorkflowRevision?: (
    workflowId: string,
    version: number,
    signal?: AbortSignal,
  ) => Promise<T.WorkflowRevisionResponse>;
  onLaunchWorkflow: (workflowId: string, input: T.WorkflowLaunchRequest) => Promise<T.WorkflowLaunchResponse>;
  loadShapes: () => Promise<T.AvailableShape[]>;
  onCreateServeWorkflow: () => void;
  onEditWorkflow: (detail: T.WorkflowDetailResponse) => void;
  onOpenWorkflow: (workflowId: string) => void;
  onOpenWorkload: (workloadId: string) => void;
  onAttachEvals: (target: AttachEvalsTarget) => void;
  onNotify?: (message: string) => void;
  canSubmit?: boolean;
  approvalAccess?: InferenceApprovalAccess;
  refreshRevision?: number;
  loadInferenceDeployments?: (signal?: AbortSignal) => Promise<T.InferenceDeploymentListItem[]>;
  onCreateInferenceDeployment?: (
    input: T.InferenceDeploymentCreateRequest,
  ) => Promise<T.InferenceDeploymentCreateResponse>;
  onOpenInferenceDeployment?: (deploymentId: string) => void;
}

export interface ServeConfigSummary {
  model: string | null;
  dpTpLabel: string | null;
  maxModelLenLabel: string | null;
  toolParser: string | null;
  reasoningParser: string | null;
  hardwareLabel: string | null;
}

const ACTIVE_STATES = new Set(["running", "provisioning", "planning", "queued"]);
const LIVE_STATES = new Set(["running", "provisioning", "queued"]);
export const DEPLOY_TONE: Record<string, T.WorkloadStatus> = {
  active: "running",
  scaled_to_zero: "queued",
  paused: "queued",
  deleting: "preempting",
};
const trimStr = (v: unknown) => (typeof v === "string" && v.trim() ? v.trim() : null);
export const unwrapElarge = (raw: unknown) => {
  const m = S.asMap(raw);
  return S.asMap(m.config ?? m.elarge_model ?? m.elm ?? m);
};
export const fmtCtx = (n?: number | null) =>
  n == null || !Number.isFinite(n) || n <= 0
    ? "—"
    : n >= 1024 && n % 1024 === 0
      ? `${n / 1024}K`
      : n >= 1000
        ? `${Math.round(n / 1000)}K`
        : String(n);

export async function loadServeBundle(
  loadWorkflows: InferencePageProps["loadWorkflows"],
  loadWorkflowDetail: InferencePageProps["loadWorkflowDetail"],
  signal: AbortSignal,
) {
  const res = await loadWorkflows({ mode: "serve", limit: 100 }, signal);
  const settled = await Promise.allSettled(res.items.slice(0, 24).map((wf) => loadWorkflowDetail(wf.id, signal)));
  const details: Record<string, T.WorkflowDetailResponse> = {};
  for (const item of settled) if (item.status === "fulfilled") details[item.value.workflow.id] = item.value;
  return { items: res.items, details };
}

export function extractServeSummary(
  detail: T.WorkflowDetailResponse | undefined,
  wf: T.WorkflowRecord,
): ServeConfigSummary {
  const base: ServeConfigSummary = {
    model: wf.model_name ?? null,
    dpTpLabel: null,
    maxModelLenLabel: null,
    toolParser: null,
    reasoningParser: null,
    hardwareLabel: null,
  };
  if (!detail) return base;
  const cfg = unwrapElarge(detail.latest_revision.elarge_config);
  const d = S.asMap(cfg.sharding).axis_dims;
  const dims = Array.isArray(d) ? (d as unknown[]) : null;
  const es = S.asMap(cfg.esurge);
  const rt = S.asMap(es.runtime);
  const ps = S.asMap(es.parsing);
  const rawMax = rt.max_model_len ?? es.max_model_len;
  const hw = detail.latest_revision.hardware;
  return {
    model: trimStr(S.asMap(cfg.model).name_or_path) ?? base.model,
    dpTpLabel:
      dims && dims.length >= 5
        ? [
            dims[1] !== undefined && `dp=${dims[1]}`,
            dims[4] !== undefined && `tp=${dims[4]}`,
            dims[2] !== undefined && dims[2] !== 1 && `fsdp=${dims[2]}`,
          ]
            .filter(Boolean)
            .join(" · ")
        : null,
    maxModelLenLabel: typeof rawMax === "number" && Number.isFinite(rawMax) && rawMax > 0 ? fmtCtx(rawMax) : null,
    toolParser: trimStr(ps.tool_parser) ?? trimStr(es.tool_parser),
    reasoningParser: trimStr(ps.reasoning_parser) ?? trimStr(es.reasoning_parser),
    hardwareLabel: hw.shape
      ? `${hw.fleet ? `${hw.fleet}/` : ""}${hw.shape}${hw.pods > 1 ? ` × ${hw.pods}` : ""}`
      : null,
  };
}

export function ServeSpecPills({
  s,
  showModel,
  iconSz = 10,
}: {
  s?: ServeConfigSummary;
  showModel?: boolean;
  iconSz?: number;
}) {
  if (!s) return null;
  const rows: Array<[string | null, string, string, Ic.LucideIcon?, number?]> = [
    [showModel ? s.model : null, "wf-pill wf-pill-model", `Model: ${s.model}`, Ic.Sparkles, 11],
    [s.dpTpLabel, "wf-pill", "Sharding axes"],
    [
      s.maxModelLenLabel && `${s.maxModelLenLabel} ctx`,
      showModel ? "wf-pill wf-pill-flow" : "wf-pill",
      "Max context length",
    ],
    [s.toolParser, "wf-pill wf-pill-code", "Tool parser", Ic.Wrench, iconSz],
    [s.reasoningParser && `think: ${s.reasoningParser}`, "wf-pill wf-pill-hook", "Reasoning parser"],
    [s.hardwareLabel, "wf-pill", "Hardware template", Ic.Cpu, iconSz],
  ];
  return (
    <>
      {rows.map(([t, c, title, I, sz]) =>
        t ? (
          <span key={title} className={c} title={showModel ? title : undefined}>
            {I && S.ico(I, sz)}
            {t}
          </span>
        ) : null,
      )}
    </>
  );
}

export function InferencePage(p: InferencePageProps) {
  const { canSubmit = false, refreshRevision = 0 } = p;
  const [st, patchSt, setStKey] = S.useForm({
    search: "",
    busyId: null as string | null,
    drawer: null as { prefill: InferenceDeploymentDraftPrefill | null } | null,
    createdKey: null as { slug: string; apiKey: string } | null,
    rerun: null as { detail: T.WorkflowDetailResponse; revisions: T.WorkflowRevisionSummary[] } | null,
    shapes: [] as T.AvailableShape[],
  });
  const [copiedId, copy] = S.useCopied(p.onNotify);
  const action = useAsyncAction();
  const serveRes = S.useQuery(
    (sig) => loadServeBundle(p.loadWorkflows, p.loadWorkflowDetail, sig),
    [p.loadWorkflowDetail, p.loadWorkflows],
    { rev: refreshRevision },
  );
  const depRes = S.useQuery((sig) => p.loadInferenceDeployments!(sig), [p.loadInferenceDeployments], {
    enabled: Boolean(p.loadInferenceDeployments),
    rev: refreshRevision,
    pollMs: 5000,
  });
  const workflows = serveRes.data?.items ?? [];
  const detailsById = serveRes.data?.details ?? {};
  const deployments = depRes.data ?? [];
  const openNewFleet = (prefill: InferenceDeploymentDraftPrefill | null = null) => {
    patchSt({ drawer: { prefill } });
    void p
      .loadShapes()
      .then(setStKey("shapes"))
      .catch(() => {});
  };
  const runForWf = (id: string, fn: () => Promise<void>, fb: string) => {
    patchSt({ busyId: id });
    void action.run(fn, fb).finally(() => patchSt({ busyId: null }));
  };
  const getDetail = (id: string) => (detailsById[id] ? Promise.resolve(detailsById[id]) : p.loadWorkflowDetail(id));
  const promoteWorkflow = (wf: T.WorkflowRecord) =>
    runForWf(
      wf.id,
      async () => {
        const detail = await getDetail(wf.id);
        const s = extractServeSummary(detail, wf);
        const rev = detail.latest_revision;
        const es = S.asMap(unwrapElarge(rev.elarge_config).esurge);
        const rt = S.asMap(es.runtime);
        const rawMax = rt.max_model_len ?? es.max_model_len;
        const rawSeqs = rt.max_num_seqs ?? es.max_num_seqs;
        openNewFleet({
          name: wf.name,
          description: wf.description,
          engine: "esurge",
          model: s.model ?? wf.model_name ?? "",
          shape: rev.hardware.shape || "v6e-8",
          fleet: rev.hardware.fleet || undefined,
          maxModelLen: typeof rawMax === "number" ? rawMax : undefined,
          maxNumSeqs: typeof rawSeqs === "number" ? rawSeqs : undefined,
          reasoningParser: s.reasoningParser ?? undefined,
          toolParser: s.toolParser ?? undefined,
          workflowId: wf.id,
          workflowVersion: rev.version,
          elargeConfig: rev.elarge_config,
          easydelRuntime: rev.runtime,
          environment: rev.environment,
          secretMounts: rev.secret_mounts,
        });
      },
      "Unable to promote workflow to managed fleet",
    );
  const openLaunch = (id: string) =>
    runForWf(
      id,
      async () => {
        const [detail, shapes, revs] = await Promise.all([
          getDetail(id),
          p.loadShapes().catch(() => [] as T.AvailableShape[]),
          p.loadWorkflowRevisions ? p.loadWorkflowRevisions(id).catch(() => null) : Promise.resolve(null),
        ]);
        patchSt({ shapes, rerun: { detail, revisions: revs?.revisions ?? [] } });
      },
      "Unable to load inference workflow for launch",
    );

  const [wfById, summariesById, servingWorkloads, activeCount, filteredWorkflows, fleetStatRows] = useMemo(() => {
    const wfMap = new Map(workflows.map((wf) => [wf.id, wf]));
    const sumMap = new Map(workflows.map((wf) => [wf.id, extractServeSummary(detailsById[wf.id], wf)]));
    const serving = p.workloads
      .filter(
        (w) =>
          w.labels?.["eyvan.workflow_mode"] === "serve" ||
          Boolean(w.serviceEndpoint) ||
          Boolean(w.labels?.["eyvan.workflow_id"] && wfMap.has(w.labels["eyvan.workflow_id"])),
      )
      .sort(
        (a, b) =>
          (ACTIVE_STATES.has(a.status) ? 0 : 1) - (ACTIVE_STATES.has(b.status) ? 0 : 1) ||
          b.submittedAt.localeCompare(a.submittedAt),
      );
    const active =
      deployments.filter((d) => d.deployment.state === "active" || d.deployment.state === "scaled_to_zero").length +
      serving.filter((w) => LIVE_STATES.has(w.status)).length;
    const q = st.search.trim().toLowerCase();
    const flt = q
      ? workflows.filter((wf) => {
          const s = sumMap.get(wf.id);
          return [wf.name, wf.description, s?.model, s?.toolParser, s?.reasoningParser, s?.hardwareLabel, ...wf.tags]
            .filter(Boolean)
            .join(" ")
            .toLowerCase()
            .includes(q);
        })
      : workflows;
    const m = { ready: 0, desired: 0, boot: 0, run: 0, wait: 0, tok: 0, hit: 0, hn: 0, ttft: 0, tn: 0 };
    for (const { deployment: d, summary: s } of deployments) {
      m.ready += s.ready_replicas;
      m.desired += d.desired_replicas;
      m.boot += s.warming_replicas + s.provisioning_replicas;
      m.run += s.total_running_requests;
      m.wait += s.total_waiting_requests;
      m.tok += s.total_tokens_per_second;
      if (s.mean_prefix_hit_rate != null) {
        m.hit += s.mean_prefix_hit_rate;
        m.hn += 1;
      }
      if (s.mean_ttft_ms != null) {
        m.ttft += s.mean_ttft_ms;
        m.tn += 1;
      }
    }
    const hit = m.hn ? m.hit / m.hn : null;
    const ttft = m.tn ? m.ttft / m.tn : null;
    const fStats: S.StatRow[] = [
      [
        "Ready Replicas",
        `${m.ready} / ${m.desired}`,
        `${S.plural(deployments.length, "managed fleet")} active`,
        m.ready > 0 ? "positive" : "warning",
        m.boot > 0 ? `${m.boot} booting` : "converged",
        m.boot > 0 ? "warning" : "positive",
      ],
      ["Throughput", `${m.tok.toFixed(1)} tok/s`, "live aggregate across ready replicas", "accent"],
      [
        "Prefix Cache Hit",
        S.pct(hit),
        "prefix-aware router + engine cache",
        hit != null && hit >= 0.5 ? "positive" : "neutral",
        ttft != null ? `TTFT ${Math.round(ttft)} ms` : undefined,
        "neutral",
      ],
      ["In-Flight", `${m.run} / ${m.wait}`, "running / queued requests", m.wait > 0 ? "warning" : "neutral"],
    ];
    return [wfMap, sumMap, serving, active, flt, fStats] as const;
  }, [deployments, detailsById, p.workloads, st.search, workflows]);

  const unifiedUrl =
    (typeof window !== "undefined" ? window.location.origin : "http://localhost:8080") + "/inference/v1";

  const renderFleetRow = (item: T.InferenceDeploymentListItem) => {
    const { deployment: dep, summary: sum } = item;
    const { engine_spec: ep, capacity_policy: cp, autoscale_policy: ap } = dep;
    const dims = S.asMap(unwrapElarge(ep.elarge_config).sharding).axis_dims;
    const tpDim = Array.isArray(dims) && dims.length >= 5 ? dims[4] : null;
    const readyPct =
      dep.desired_replicas > 0 ? Math.min(100, Math.round((sum.ready_replicas / dep.desired_replicas) * 100)) : 0;
    const specs = [
      ep.served_model_name || ep.model,
      ep.engine,
      ep.max_model_len != null && `${fmtCtx(ep.max_model_len)} ctx`,
      tpDim != null && `tp=${String(tpDim)}`,
      [ep.reasoning_parser, ep.tool_parser].filter(Boolean).join(" / "),
      `${cp.shape} ${cp.capacity_class}${cp.spot_strict ? " strict" : ""}`,
      cp.zones.join(", "),
    ].filter((x): x is string => Boolean(x));
    const bootSub = [
      `min ${ap.min_replicas}`,
      `max ${ap.max_replicas}`,
      sum.warming_replicas > 0 && `${sum.warming_replicas} warm`,
      sum.provisioning_replicas > 0 && `${sum.provisioning_replicas} prov`,
    ]
      .filter(Boolean)
      .join(" · ");
    const metrics: Array<[string, string, string, string?]> = [
      [
        "Throughput",
        `${sum.total_tokens_per_second.toFixed(1)} tok/s`,
        `TTFT ${sum.mean_ttft_ms != null ? `${Math.round(sum.mean_ttft_ms)} ms` : "—"}`,
      ],
      ["Cache", S.pct(sum.mean_prefix_hit_rate, "% hit"), `KV ${S.pct(sum.mean_kv_utilization)}`],
      ["In-Flight", `${sum.total_running_requests} / ${sum.total_waiting_requests}`, "running / queued"],
      ["Endpoint", item.deployment_endpoint_path, `rev ${dep.revision}`, "inf-fleet-metric-route"],
    ];
    const openDep = () => p.onOpenInferenceDeployment?.(dep.id);
    return (
      <article key={dep.id} className="inf-fleet-row" data-testid={`managed-deployment-${dep.id}`}>
        <div className="inf-fleet-row-head">
          <div className="inf-fleet-identity">
            {S.tb(dep.name, openDep, "inf-fleet-title")}
            {S.badge(dep.state, DEPLOY_TONE[dep.state] ?? "cancelled")}
            <span className="inf-fleet-scope">
              {dep.org_id}/{dep.project_id}
            </span>
            {(sum.preemption_warn_replicas > 0 || sum.draining_replicas > 0) && (
              <span className="inf-warn-cell">
                {S.ico(Ic.AlertTriangle, 11)}
                {sum.preemption_warn_replicas} warn · {sum.draining_replicas} drain
              </span>
            )}
          </div>
          <div className="inf-fleet-actions">
            <span className="inf-fleet-key monospace" title="Shared deployment API key prefix">
              {dep.api_key_prefix}
            </span>
            {S.uiBtn(null, "Manage", openDep, "secondary", { after: Ic.ArrowRight })}
          </div>
        </div>
        <div className="inf-fleet-specs monospace">
          {specs.map((part, i) => (
            <span key={i} className="inf-spec-token">
              {i > 0 && (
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
            {S.progress(
              readyPct,
              `${dep.name} replica readiness`,
              sum.ready_replicas >= dep.desired_replicas ? "green" : "accent",
            )}
            <span className="inf-fleet-metric-sub">{bootSub}</span>
          </div>
          {metrics.map(([label, val, sub, cls]) => (
            <div key={label} className={S.cx("inf-fleet-metric", cls)}>
              <span className="inf-fleet-metric-label">{label}</span>
              <strong className={S.cx("inf-fleet-metric-val", cls && "inf-truncate")} title={cls ? val : undefined}>
                {val}
              </strong>
              <span className="inf-fleet-metric-sub">{sub}</span>
            </div>
          ))}
        </div>
      </article>
    );
  };

  const renderServing = (wl: T.WorkloadSummary) => {
    const wfId = wl.labels?.["eyvan.workflow_id"];
    const linked = wfId ? wfById.get(wfId) : undefined;
    const r = wl.resources;
    const accel = r.accelerator
      ? `${r.accelerator}${r.slices && r.slices > 1 ? ` × ${r.slices}` : ""}`
      : `${r.cpu} CPU`;
    const target: AttachEvalsTarget = wl.serviceEndpoint
      ? { endpointUrl: wl.serviceEndpoint, servedModel: linked?.model_name ?? wl.name }
      : wfId
        ? { inferenceWorkflowId: wfId }
        : {};
    const openWl = () => p.onOpenWorkload(wl.id);
    return (
      <article key={wl.id} className="inf-endpoint-card" data-testid={`serving-workload-${wl.id}`}>
        <div className="wf-card-top">
          <div className="wf-card-title-group">
            {S.uiBtn(null, wl.name, openWl, "title")}
            {S.badge(wl.status, wl.status, true)}
          </div>
          <span className="wf-pill">{accel}</span>
        </div>
        {wl.serviceEndpoint ? (
          <div className="inf-endpoint-url mono" title={wl.serviceEndpoint}>
            {S.ico(Ic.Radio, 11)}
            <span>{wl.serviceEndpoint}</span>
          </div>
        ) : (
          <div className="inf-endpoint-meta">
            <span>Submitted {formatDateTime(wl.submittedAt)}</span>
            {linked && <span>· {linked.name}</span>}
          </div>
        )}
        <div className="wf-card-actions">
          {S.uiBtn(Ic.Target, "Attach Evals", () => p.onAttachEvals(target), "attach-primary")}
          {S.uiBtn(Ic.Eye, "Workload", openWl, "sm")}
        </div>
      </article>
    );
  };

  const renderWorkflow = (wf: T.WorkflowRecord) => {
    const busy = st.busyId === wf.id;
    const openWf = () => p.onOpenWorkflow(wf.id);
    const editWf = () =>
      runForWf(wf.id, async () => p.onEditWorkflow(await getDetail(wf.id)), "Unable to open inference workflow editor");
    return (
      <article key={wf.id} className="panel wf-card inf-serve-card" data-testid={`inference-card-${wf.id}`}>
        <div className="wf-card-top">
          <div className="wf-card-title-group">
            {S.uiBtn(null, wf.name, openWf, "title")}
            <span className="wf-pill wf-pill-flow">v{wf.latest_version}</span>
            <WorkflowVisibilityPill visibility={wf.visibility} />
          </div>
          {wf.latest_workload_state &&
            S.badge(wf.latest_workload_state, workloadStatus(wf.latest_workload_state), true)}
        </div>
        {wf.description && <p className="wf-card-desc">{wf.description}</p>}
        <div className="inf-spec-strip">
          <ServeSpecPills s={summariesById.get(wf.id)} showModel />
        </div>
        <div className="wf-card-meta">
          <span>
            by <strong>{wf.owner}</strong>
          </span>
          <span>·</span>
          <span>{S.plural(wf.launch_count, "launch", "launches")}</span>
          <span>·</span>
          <span>Updated {formatDateTime(wf.updated_at)}</span>
        </div>
        <div className="wf-card-actions">
          {canSubmit && S.uiBtn(Ic.Play, "Launch Server", () => openLaunch(wf.id), "primary-sm", busy)}
          {canSubmit &&
            p.onCreateInferenceDeployment &&
            S.uiBtn(Ic.Rocket, "Promote to Fleet", () => promoteWorkflow(wf), "sm", busy)}
          {canSubmit && p.approvalAccess && (
            <InferenceApproval
              key={JSON.stringify([
                p.approvalAccess.subject,
                p.approvalAccess.orgId,
                p.approvalAccess.projectId,
                wf.latest_version,
              ])}
              access={p.approvalAccess}
              workflow={wf}
            />
          )}
          {S.uiBtn(Ic.Target, "Attach Evals", () => p.onAttachEvals({ inferenceWorkflowId: wf.id }), "attach")}
          {wf.can_manage && S.uiBtn(Ic.Pencil, "Edit", editWf, "sm", busy)}
          {S.uiBtn(Ic.Eye, "Inspect", openWf, "sm")}
        </div>
      </article>
    );
  };

  return (
    <div className="page-stack">
      <section className="index-heading inf-topbar">
        <div className="inf-topbar-left">
          <div className="inf-topbar-title">
            <h1>Inference</h1>
            <span className="inf-topbar-count tabular">
              {activeCount} active · {S.plural(workflows.length, "serve workflow")}
            </span>
          </div>
          {p.loadInferenceDeployments && (
            <div className="inf-topbar-endpoint">
              <span className="inf-topbar-label">Unified Router</span>
              <code className="monospace">{unifiedUrl}</code>
              {S.uiBtn(
                Ic.Copy,
                copiedId === "unified" ? "Copied" : "Copy /inference/v1",
                () => copy("unified", unifiedUrl, "Copied unified /inference/v1 endpoint URL"),
                "text",
              )}
            </div>
          )}
        </div>
        <div className="inf-topbar-actions">
          {canSubmit &&
            p.onCreateInferenceDeployment &&
            S.uiBtn(Ic.Rocket, "New Managed Fleet", () => openNewFleet(null), "primary")}
          {canSubmit &&
            S.uiBtn(
              Ic.Plus,
              "New eSurge Endpoint",
              p.onCreateServeWorkflow,
              p.onCreateInferenceDeployment ? "secondary" : "primary",
            )}
          {S.uiBtn(Ic.Target, "Open Eval Studio", () => p.onAttachEvals({}))}
        </div>
      </section>
      {st.createdKey && <S.CopyOnce label={`Shared API Key for ${st.createdKey.slug}`} value={st.createdKey.apiKey} />}
      {S.errCard(action.error, "Unable to complete inference action")}
      {p.loadInferenceDeployments &&
        deployments.length > 0 &&
        S.statGrid(fleetStatRows, "metric-grid metric-grid-four")}
      {p.loadInferenceDeployments && (
        <S.RegionPanel
          testId="managed-inference-section"
          title="Managed Inference Fleets"
          subtitle="Spot-resilient multi-replica fleets behind prefix-aware /inference/v1 routing"
        >
          {S.errCard(depRes.errorMessage, "Unable to load managed fleets", { retry: depRes.reload })}
          {depRes.error && !deployments.length ? null : depRes.loading && deployments.length === 0 ? (
            <S.LoadingState label="Loading managed inference fleets" />
          ) : (
            S.emptyOr(
              deployments,
              "No managed inference fleets yet",
              canSubmit
                ? "Create a managed fleet to route requests across replicas with one shared API key."
                : "Ask a project submitter to deploy a managed inference fleet.",
              (list) => <div className="inf-fleet-list">{list.map(renderFleetRow)}</div>,
              Ic.Server,
            )
          )}
        </S.RegionPanel>
      )}
      {servingWorkloads.length > 0 && (
        <section className="panel inf-section">
          <div className="inf-section-head">
            <div>
              <h3>Active &amp; Recent Serving Workloads</h3>
              <p>Live eSurge deployments in this project scope. Attach benchmarks directly to a running endpoint.</p>
            </div>
            <span className="wf-pill">{servingWorkloads.length} workloads</span>
          </div>
          <div className="inf-endpoint-grid">{servingWorkloads.slice(0, 8).map(renderServing)}</div>
        </section>
      )}
      <S.Panel
        className="data-panel"
        title="Saved eSurge Serve Workflows"
        subtitle="Reusable eLarge serving templates with sharding, context length, and parsers"
        actions={
          workflows.length > 0 &&
          S.searchBox(st.search, setStKey("search"), "Search inference workflows", "Search model, name, parser…")
        }
      >
        {S.errCard(serveRes.errorMessage, "Unable to load inference workflows", { retry: serveRes.reload })}
        {serveRes.error && !workflows.length ? null : serveRes.loading && workflows.length === 0 ? (
          <S.LoadingState label="Loading inference workflows" />
        ) : filteredWorkflows.length === 0 ? (
          <div className="inf-quiet-empty">
            <span>
              {workflows.length === 0
                ? "No saved serve workflows in this project scope."
                : "No inference workflows match your search."}
            </span>
            {workflows.length > 0 && S.btn("Clear search", () => patchSt({ search: "" }))}
            {canSubmit &&
              workflows.length === 0 &&
              S.uiBtn(Ic.Plus, "Create serve workflow in Studio", p.onCreateServeWorkflow, "text")}
          </div>
        ) : (
          <div className="wf-card-grid">{filteredWorkflows.map(renderWorkflow)}</div>
        )}
      </S.Panel>
      {st.rerun && (
        <WorkflowRerunDrawer
          open
          workflow={st.rerun.detail.workflow}
          revision={st.rerun.detail.latest_revision}
          revisions={st.rerun.revisions}
          shapes={st.shapes}
          loadRevision={
            p.loadWorkflowRevision
              ? (v, sig) => p.loadWorkflowRevision!(st.rerun!.detail.workflow.id, v, sig)
              : undefined
          }
          onClose={() => patchSt({ rerun: null })}
          onLaunch={async (input) => {
            const res = await p.onLaunchWorkflow(st.rerun!.detail.workflow.id, input);
            p.onNotify?.(`Launched eSurge server ${res.launch.workload_id}`);
            if (res.launch.workload_id) p.onOpenWorkload(res.launch.workload_id);
            return res;
          }}
        />
      )}
      {p.onCreateInferenceDeployment && (
        <InferenceDeploymentDrawer
          open={st.drawer !== null}
          prefill={st.drawer?.prefill ?? null}
          shapes={st.shapes}
          onClose={() => patchSt({ drawer: null })}
          onCreate={async (input) => {
            const res = await p.onCreateInferenceDeployment!(input);
            if (res.api_key) patchSt({ createdKey: { slug: res.deployment.slug, apiKey: res.api_key } });
            p.onNotify?.(`Deployed managed inference fleet ${res.deployment.slug}`);
            depRes.reload();
          }}
        />
      )}
    </div>
  );
}
