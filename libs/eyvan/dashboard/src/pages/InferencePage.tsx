// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import "../styles/evals-inference.css";
import * as Ic from "lucide-react";
import { useMemo, type ReactNode } from "react";

import { workloadStatus } from "../api/client";
import { ActionMenu } from "../components/ActionMenu";
import { InferenceApproval, type InferenceApprovalAccess } from "../components/InferenceApproval";
import { InferenceDeploymentDrawer } from "../components/InferenceDeploymentDrawer";
import {
  CLASS_LABEL,
  unwrapElarge,
  yamlFields,
  type InferenceDeploymentDraftPrefill,
} from "../components/inferenceDeploymentForm";
import * as S from "../components/ui";
import { WorkflowRerunDrawer } from "../components/WorkflowRerunDrawer";
import { formatDateTime, formatHardware, formatMesh } from "../lib/format";
import { eventLabel } from "../lib/status";
import { useAsyncAction } from "../lib/usePolledResource";
import type * as T from "../types";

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
  meshLabel: string | null;
  maxModelLenLabel: string | null;
  toolParser: string | null;
  reasoningParser: string | null;
  hardwareLabel: string | null;
}

const ACTIVE_STATES = new Set(["running", "provisioning", "planning", "queued"]);
const DEPLOY_TONE: Partial<Record<T.InferenceDeploymentState, T.WorkloadStatus>> = {
  active: "running",
  scaled_to_zero: "queued",
  paused: "queued",
  deleting: "preempting",
};
export const deploymentBadge = (state: T.InferenceDeploymentState, chip = false) =>
  S.statusPill(DEPLOY_TONE[state] ?? "cancelled", eventLabel(state), { chip });
export const capacityLabel = (c: T.InferenceCapacityPolicy) =>
  `${c.capacity_class === "on_demand" || c.capacity_class === "reserved" ? CLASS_LABEL[c.capacity_class] : CLASS_LABEL.spot}${c.capacity_class === "spot" && c.spot_strict ? " only" : ""}`;
export const fmtCtx = (n?: number | null) =>
  n == null || !Number.isFinite(n) || n <= 0
    ? "-"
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
    meshLabel: null,
    maxModelLenLabel: null,
    toolParser: null,
    reasoningParser: null,
    hardwareLabel: null,
  };
  if (!detail) return base;
  const { elarge_config: config, hardware: hw } = detail.latest_revision;
  const sharding = S.asMap(unwrapElarge(config).sharding);
  const yaml = yamlFields(config);
  const context = Number(yaml.maxModelLen);
  return {
    model: yaml.model ?? base.model,
    meshLabel: Array.isArray(sharding.axis_dims) ? formatMesh(sharding.axis_dims, sharding.axis_names) : null,
    maxModelLenLabel: context > 0 ? fmtCtx(context) : null,
    toolParser: yaml.toolParser ?? null,
    reasoningParser: yaml.reasoningParser ?? null,
    hardwareLabel: hw.shape
      ? `${hw.fleet ? `${hw.fleet}/` : ""}${hw.shape}${hw.pods > 1 ? ` × ${hw.pods}` : ""}`
      : null,
  };
}

export type PairItem = readonly [string, ReactNode] | false | null | undefined | "";

/** Label/value pairs. `dl` by default; `span` when the pairs sit inside phrasing content such as a button. */
export function Pairs({
  items,
  inline = false,
  as = "dl",
  cls,
  keyCls,
}: {
  items: readonly PairItem[];
  inline?: boolean;
  as?: "dl" | "span";
  cls?: string;
  keyCls?: string;
}) {
  const shown = items.filter((it): it is readonly [string, ReactNode] => Boolean(it));
  const rootCls = S.cx("ei-pairs", inline && "ei-pairs-inline", cls);
  if (as === "span")
    return (
      <span className={rootCls}>
        {shown.map(([k, v]) => (
          <span key={k} className="ei-pair">
            <span className={S.cx("ei-k", keyCls)}>{k}</span>
            <span className="ei-v">{v}</span>
          </span>
        ))}
      </span>
    );
  return (
    <dl className={rootCls}>
      {shown.map(([k, v]) => (
        <div key={k} className="ei-pair">
          <dt className={S.cx("ei-k", keyCls)}>{k}</dt>
          <dd className="ei-v">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function ServeSpecMeta({ s, version }: { s?: ServeConfigSummary; version?: number }) {
  return (
    <Pairs
      as="span"
      inline
      cls="ei-spec"
      items={[
        version !== undefined && ["Version", `v${version}`],
        s?.maxModelLenLabel && ["Context", s.maxModelLenLabel],
        s?.meshLabel && ["Sharding", s.meshLabel],
        s?.toolParser && ["Tool parser", s.toolParser],
        s?.reasoningParser && ["Reasoning parser", s.reasoningParser],
        s?.hardwareLabel && ["Hardware", s.hardwareLabel],
      ]}
    />
  );
}

/** A copyable value: mono text on a quiet fill plus an icon-only copy button that shows a check for 2s. */
export function CopyValue({
  value,
  notify,
  onNotify,
  testId,
}: {
  value: string;
  notify?: string;
  onNotify?: (message: string) => void;
  testId?: string;
}) {
  const [copiedId, copy] = S.useCopied(onNotify, 2000);
  const done = copiedId === "value";
  return (
    <span className="ei-copy-value">
      <code className="mono" data-testid={testId} title={value}>
        {value}
      </code>
      {S.uiBtn(done ? Ic.Check : Ic.Copy, null, () => copy("value", value, notify), "icon-sm", {
        aria: `Copy ${value}`,
        title: done ? "Copied" : "Copy",
        cls: "ei-copy-icon",
      })}
    </span>
  );
}

/** Panel title with a quiet count, e.g. "Deployments 3". */
const countTitle = (label: string, n: number) => (
  <h2>
    {label} <span className="ei-title-count">{n}</span>
  </h2>
);

const cellStack = (main: ReactNode, sub?: ReactNode, mainCls?: string) => (
  <span className="ei-cell-stack">
    <span className={mainCls}>{main}</span>
    {sub && <span className="ei-sub">{sub}</span>}
  </span>
);
const tableOpts = <R,>(rowTestId: (r: R) => string) => ({
  cls: "ei-table ei-stack",
  rawCls: true,
  wrapCls: "ei-table-wrap ei-stack-wrap",
  rowTestId,
});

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
  const canDeploy = canSubmit && Boolean(p.onCreateInferenceDeployment);
  const openDeploy = (prefill: InferenceDeploymentDraftPrefill | null = null) => patchSt({ drawer: { prefill } });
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
        const rev = detail.latest_revision;
        openDeploy({
          name: wf.name,
          description: wf.description,
          model: wf.model_name ?? undefined,
          shape: rev.hardware.shape || undefined,
          fleet: rev.hardware.fleet || undefined,
          pods: rev.hardware.pods,
          zones: rev.hardware.zone ? [rev.hardware.zone] : [],
          workflowId: wf.id,
          workflowVersion: rev.version,
          elargeConfig: rev.elarge_config,
          easydelRuntime: rev.runtime,
          environment: rev.environment,
          secretMounts: rev.secret_mounts,
        });
      },
      "Could not open the deploy form for this workflow",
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
      "Could not load the inference workflow to launch it",
    );

  const [wfById, summariesById, servingWorkloads, filteredWorkflows, fleetSummary] = useMemo(() => {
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
    const summary: PairItem[] = [
      ["Ready replicas", `${m.ready} / ${m.desired}`],
      m.boot > 0 && ["Starting", String(m.boot)],
      ["Throughput", `${m.tok.toFixed(1)} tok/s`],
      ["Prefix cache hit", S.pct(m.hn ? m.hit / m.hn : null)],
      m.tn > 0 && ["Mean TTFT", `${Math.round(m.ttft / m.tn)} ms`],
      ["Running / queued", `${m.run} / ${m.wait}`],
    ];
    return [wfMap, sumMap, serving, flt, summary] as const;
  }, [deployments, detailsById, p.workloads, st.search, workflows]);

  const origin = typeof window !== "undefined" ? window.location.origin : "http://localhost:8080";
  const unifiedUrl = `${origin}/inference/v1`;
  const hasDeployments = deployments.length > 0;
  const nothingServed =
    serveRes.data !== undefined &&
    !serveRes.error &&
    (!p.loadInferenceDeployments || (depRes.data !== undefined && !depRes.error)) &&
    workflows.length === 0 &&
    !hasDeployments &&
    servingWorkloads.length === 0;

  const deploymentCols = S.cols<T.InferenceDeploymentListItem>([
    [
      "name",
      "Name",
      ({ deployment: dep }) =>
        cellStack(
          S.rb(dep.name, () => p.onOpenInferenceDeployment?.(dep.id), "ei-link"),
          <span className="mono">{dep.slug}</span>,
        ),
    ],
    [
      "model",
      "Model",
      ({ deployment: { engine_spec: ep } }) =>
        cellStack(
          ep.served_model_name || ep.model,
          ep.max_model_len != null ? `${ep.engine}, ${fmtCtx(ep.max_model_len)} context` : ep.engine,
          "mono",
        ),
    ],
    [
      "status",
      "Status",
      ({ deployment: dep, summary: sum }) =>
        cellStack(
          deploymentBadge(dep.state),
          sum.preemption_warn_replicas + sum.draining_replicas > 0 && (
            <span className="ei-warn">
              {S.plural(sum.preemption_warn_replicas, "preemption warning")}, {sum.draining_replicas} draining
            </span>
          ),
        ),
    ],
    [
      "replicas",
      "Replicas",
      ({ deployment: dep, summary: sum }) => {
        const pct = dep.desired_replicas > 0 ? Math.min(100, (sum.ready_replicas / dep.desired_replicas) * 100) : 0;
        const booting = sum.warming_replicas + sum.provisioning_replicas;
        return (
          <span className="ei-cell-stack ei-progress-cell">
            <span className="tabular">
              {sum.ready_replicas} / {dep.desired_replicas} ready
            </span>
            <span
              className={S.cx("ei-bar", pct >= 100 && "ei-bar-done")}
              role="progressbar"
              aria-label={`${dep.name} replica readiness`}
              aria-valuenow={Math.round(pct)}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <span style={{ width: `${pct}%` }} />
            </span>
            <span className="ei-sub">
              {booting > 0
                ? `${booting} starting`
                : `Min ${dep.autoscale_policy.min_replicas}, max ${dep.autoscale_policy.max_replicas}`}
            </span>
          </span>
        );
      },
    ],
    [
      "tps",
      "Throughput",
      ({ summary: sum }) =>
        cellStack(
          `${sum.total_tokens_per_second.toFixed(1)} tok/s`,
          sum.mean_ttft_ms != null ? `TTFT ${Math.round(sum.mean_ttft_ms)} ms` : undefined,
          "tabular",
        ),
    ],
    [
      "endpoint",
      "Endpoint",
      (item) => (
        <span className="ei-copy-cell">
          <code className="mono">{item.deployment_endpoint_path}</code>
          <S.CopyBtn
            text={`${origin}${item.deployment_endpoint_path}`}
            label="Copy"
            aria={`Copy endpoint for ${item.deployment.name}`}
            cls="text-button"
          />
        </span>
      ),
    ],
    ["hardware", "Hardware", ({ deployment: { capacity_policy: cp } }) => cellStack(cp.shape, capacityLabel(cp))],
  ]);

  const servingCols = S.cols<T.WorkloadSummary>([
    [
      "name",
      "Workload",
      (wl) => {
        const wfId = wl.labels?.["eyvan.workflow_id"];
        const linked = wfId ? wfById.get(wfId) : undefined;
        return cellStack(
          S.rb(wl.name, () => p.onOpenWorkload(wl.id), "ei-link"),
          linked?.name,
        );
      },
    ],
    ["status", "Status", (wl) => S.badge(wl.status, wl.status, true)],
    ["hw", "Hardware", (wl) => formatHardware(wl.resources).label],
    [
      "endpoint",
      "Endpoint",
      (wl) =>
        wl.serviceEndpoint ? (
          <span className="ei-copy-cell">
            <code className="mono">{wl.serviceEndpoint}</code>
            <S.CopyBtn text={wl.serviceEndpoint} label="Copy" aria={`Copy endpoint for ${wl.name}`} cls="text-button" />
          </span>
        ) : (
          <span className="ei-sub">Submitted {formatDateTime(wl.submittedAt)}</span>
        ),
    ],
    [
      "actions",
      <span className="sr-only">Actions</span>,
      (wl) => {
        const wfId = wl.labels?.["eyvan.workflow_id"];
        const linked = wfId ? wfById.get(wfId) : undefined;
        const target: AttachEvalsTarget = wl.serviceEndpoint
          ? { endpointUrl: wl.serviceEndpoint, servedModel: linked?.model_name ?? wl.name }
          : wfId
            ? { inferenceWorkflowId: wfId }
            : {};
        return (
          <span className="ei-row-actions">{S.uiBtn(Ic.Target, "Evaluate", () => p.onAttachEvals(target), "sm")}</span>
        );
      },
      "ei-col-actions",
    ],
  ]);

  const workflowCols = S.cols<T.WorkflowRecord>([
    [
      "name",
      "Workflow",
      (wf) =>
        cellStack(
          S.rb(wf.name, () => p.onOpenWorkflow(wf.id), "ei-link"),
          wf.description && (
            <span className="ei-one-line" title={wf.description}>
              {wf.description}
            </span>
          ),
        ),
      "ei-col-name",
    ],
    ["model", "Model", (wf) => <span className="mono">{summariesById.get(wf.id)?.model ?? "No model set"}</span>],
    ["context", "Context", (wf) => summariesById.get(wf.id)?.maxModelLenLabel ?? "Default", "tabular"],
    [
      "hardware",
      "Hardware",
      (wf) => {
        const s = summariesById.get(wf.id);
        return cellStack(s?.hardwareLabel ?? "Not set", s?.meshLabel);
      },
    ],
    [
      "status",
      "Last launch",
      (wf) =>
        cellStack(
          wf.latest_workload_state ? (
            S.badge(workloadStatus(wf.latest_workload_state), undefined, true)
          ) : (
            <span className="ei-sub">Never launched</span>
          ),
          wf.launch_count > 0 && S.plural(wf.launch_count, "launch", "launches"),
        ),
    ],
    [
      "actions",
      <span className="sr-only">Actions</span>,
      (wf) => {
        const busy = st.busyId === wf.id;
        const editWf = () =>
          runForWf(wf.id, async () => p.onEditWorkflow(await getDetail(wf.id)), "Could not open the workflow editor");
        return (
          <span className="ei-row-actions ei-row-actions-wide">
            {canSubmit &&
              S.uiBtn(null, "Run one server", () => openLaunch(wf.id), "sm", {
                disabled: busy,
                title: "A single job, no autoscaling",
              })}
            {canDeploy &&
              S.uiBtn(null, "Deploy with autoscaling", () => promoteWorkflow(wf), "sm", {
                disabled: busy,
                title: "Replicas behind one URL and key",
              })}
            <ActionMenu
              label={`More actions for ${wf.name}`}
              disabled={busy}
              items={[
                {
                  label: "Evaluate",
                  icon: Ic.Target,
                  onSelect: () => p.onAttachEvals({ inferenceWorkflowId: wf.id }),
                },
                ...(wf.can_manage ? [{ label: "Edit", icon: Ic.Pencil, onSelect: editWf }] : []),
              ]}
            />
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
          </span>
        );
      },
      "ei-col-actions",
    ],
  ]);

  return (
    <div className="page-stack ei-page">
      <header className="index-heading ei-head">
        <div className="ei-head-title">
          <h1>Inference</h1>
        </div>
        {!nothingServed && (
          <div className="ei-actions">
            {canSubmit &&
              S.uiBtn(Ic.Plus, "New serve workflow", p.onCreateServeWorkflow, canDeploy ? "secondary" : "primary")}
            {canDeploy && S.uiBtn(Ic.Rocket, "Deploy model", () => openDeploy(), "primary")}
          </div>
        )}
      </header>
      {st.createdKey && <S.CopyOnce label={`API key for ${st.createdKey.slug}`} value={st.createdKey.apiKey} />}
      {S.errCard(action.error, "Inference action failed")}
      {nothingServed ? (
        <section className="panel ei-panel ei-start" aria-labelledby="ei-start-title" data-testid="inference-empty">
          <h2 id="ei-start-title">No models served yet</h2>
          <p>
            {canDeploy
              ? "Deploy a model to get an OpenAI-compatible endpoint with autoscaling replicas and an API key."
              : "Ask a project member who can submit work to deploy a model."}
          </p>
          {canDeploy && (
            <div className="ei-start-actions">
              {S.uiBtn(Ic.Rocket, "Deploy model", () => openDeploy(), "primary")}
              {S.rb(
                "Or save a serve workflow to launch a single eSurge server",
                p.onCreateServeWorkflow,
                "ei-text-link",
              )}
            </div>
          )}
        </section>
      ) : null}
      {hasDeployments && (
        <section className="panel ei-panel ei-copy-list" aria-label="Unified router">
          <div className="ei-copy-row">
            <div className="ei-copy-text">
              <h2>Unified router</h2>
              <p>OpenAI and Anthropic compatible endpoint shared by every deployment below.</p>
            </div>
            <CopyValue value={unifiedUrl} notify="Copied the unified router URL" onNotify={p.onNotify} />
          </div>
        </section>
      )}
      {p.loadInferenceDeployments && !nothingServed && (
        <S.Panel
          className="ei-panel"
          testId="managed-inference-section"
          title={countTitle("Deployments", deployments.length)}
          subtitle="Models served from replicas that scale with load. Refreshes every 5 seconds."
        >
          {S.errCard(depRes.errorMessage, "Could not load deployments", { retry: depRes.reload, wrap: true })}
          {depRes.error && !deployments.length ? null : depRes.loading && deployments.length === 0 ? (
            <S.LoadingState label="Loading deployments" />
          ) : deployments.length === 0 ? (
            S.empty(
              "No deployments yet",
              canDeploy
                ? "Deploy a model to serve it from several replicas behind one API key."
                : "Ask a project member who can submit work to deploy a model.",
              Ic.Server,
            )
          ) : (
            <>
              <div className="ei-panel-strip">
                <Pairs inline items={fleetSummary} />
              </div>
              {S.tbl(
                deployments,
                deploymentCols,
                (d) => d.deployment.id,
                tableOpts<T.InferenceDeploymentListItem>((d) => `managed-deployment-${d.deployment.id}`),
              )}
            </>
          )}
        </S.Panel>
      )}
      {servingWorkloads.length > 0 && (
        <S.Panel
          className="ei-panel"
          title={countTitle("Serving workloads", servingWorkloads.length)}
          subtitle="eSurge servers launched from workflows in this project. Evaluate a running endpoint directly."
        >
          {S.tbl(
            servingWorkloads.slice(0, 8),
            servingCols,
            (wl) => wl.id,
            tableOpts<T.WorkloadSummary>((wl) => `serving-workload-${wl.id}`),
          )}
        </S.Panel>
      )}
      {(workflows.length > 0 || serveRes.error) && (
        <S.Panel
          className="ei-panel"
          title={countTitle("Serve workflows", workflows.length)}
          subtitle={
            canSubmit ? (
              <p>
                <strong>Run one server</strong> starts a single job, no autoscaling.
                {canDeploy && (
                  <>
                    {" "}
                    <strong>Deploy with autoscaling</strong> starts replicas behind one URL and key.
                  </>
                )}
              </p>
            ) : (
              "Saved setups for serving a model."
            )
          }
          actions={
            workflows.length > 0 &&
            S.searchBox(st.search, setStKey("search"), "Search inference workflows", "Search model, name, parser")
          }
        >
          {S.errCard(serveRes.errorMessage, "Could not load serve workflows", { retry: serveRes.reload, wrap: true })}
          {serveRes.error && !workflows.length ? null : filteredWorkflows.length === 0 ? (
            <div className="ei-empty-inline ei-inset">
              <p>No serve workflows match this search.</p>
              {S.btn("Clear search", () => patchSt({ search: "" }))}
            </div>
          ) : (
            S.tbl(
              filteredWorkflows,
              workflowCols,
              (wf) => wf.id,
              tableOpts<T.WorkflowRecord>((wf) => `inference-card-${wf.id}`),
            )
          )}
        </S.Panel>
      )}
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
          loadShapes={p.loadShapes}
          onClose={() => patchSt({ drawer: null })}
          onCreate={async (input) => {
            const res = await p.onCreateInferenceDeployment!(input);
            if (res.api_key) patchSt({ createdKey: { slug: res.deployment.slug, apiKey: res.api_key } });
            p.onNotify?.(`Deployed ${res.deployment.slug}`);
            depRes.reload();
          }}
        />
      )}
    </div>
  );
}
