// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Icon from "lucide-react";
import { useCallback, useEffect, useMemo, useState, useSyncExternalStore, type ReactNode } from "react";

import type { EyvanApiClient } from "../api/client";
import { AUTH_CHANGED_EVENT, authRevision } from "../auth/oidc";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { LogViewer } from "../components/LogViewer";
import { ReclaimBanner, reclaimPolicyLabel } from "../components/ReclaimBanner";
import { StagePipeline, pipelineCaption, type PipelineVariant } from "../components/StagePipeline";
import * as S from "../components/ui";
import {
  formatCrossRegionBanDetail,
  getCrossRegionTransferBanReason,
  isCrossRegionTransferBanReason,
} from "../lib/crossRegionPolicy";
import { formatAcceleratorRequest, formatDateTime, formatMoney, formatSpend, percent } from "../lib/format";
import { errorMessageOf, useKeyedQuery } from "../lib/usePolledResource";
import type * as T from "../types";
import { DeviceMetricsPanel } from "./DeviceMetricsPanel";
import { PersonalWatches, type WatchAccess } from "./PersonalWatches";

type DetailTab = "overview" | "timeline" | "logs" | "alerts";
type ActionKind = "cancel" | "checkpoint" | "retry" | "kick";
type ActionBtn = readonly [string, Icon.LucideIcon, string, () => void, string?];
type CardSpec = readonly [string, string, ReactNode, boolean?];

const PIPES: ReadonlyArray<readonly [PipelineVariant, string, string]> = [
  ["rail", "Rail", "Stage rail - status forward"],
  ["bar", "To scale", "Measured bar - duration proportional"],
  ["ledger", "Ledger", "Exceptions only - what held the run"],
];
const HEAVY_GAP_S = 600;
const FOLLOW_LIMIT = 2_000;
const TERMINAL = new Set(["succeeded", "failed", "cancelled", "completed"]);
const WAITING = new Set(["queued", "planning", "provisioning", "preempting"]);
const ACTIVE = new Set(["running", "provisioning", "checkpointing"]);
const NO_CANCEL = new Set(["completed", "failed", "cancelled", "preempting"]);
const HBM_PER_CHIP: Record<string, number> = { v4: 32, v5e: 16, v5p: 95, v5: 95, v6e: 32 };
const ALLOC_TONE = { ready: "healthy", starting: "activating" } as const;
const INIT_LOG = {
  following: false,
  connected: false,
  followError: null as string | null,
  attemptNotice: null as string | null,
  droppedCount: 0,
  entries: [] as T.LogEntry[],
};

export interface LogFollowHandlers {
  onRecord: (entry: T.LogEntry) => void;
  onAttemptChanged: (attempt: number) => void;
  onConnectionChange?: (connected: boolean) => void;
}

interface WorkloadDetailPageProps {
  workload: T.WorkloadDetail;
  watchAccess?: WatchAccess & { client: Partial<Pick<EyvanApiClient, "getWorkloadDeviceMetrics">> };
  onBack: () => void;
  onAction: (action: ActionKind) => void;
  canOperate: boolean;
  loadExplanation: (id: string, signal: AbortSignal) => Promise<T.WorkloadExplanation>;
  loadCost: (id: string, signal: AbortSignal) => Promise<T.WorkloadSpend>;
  followLogs?: (handlers: LogFollowHandlers, signal: AbortSignal) => Promise<void>;
  onOpenRun?: (runId: string) => void;
  onOpenWorkflow?: (workflowId: string) => void;
}

const fmtGap = (seconds: number, full = true) => {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const r = seconds % 60;
  return h > 0 ? (full ? `${h}h ${m}m ${r}s` : `${h}h ${m}m`) : m > 0 ? `${m}m ${r}s` : `${r}s`;
};
const formatWaited = (iso: string) => {
  const t = new Date(iso).getTime();
  return Number.isFinite(t) ? fmtGap(Math.max(0, Math.round((Date.now() - t) / 1000)), false) : "";
};
const hbmGb = (accel: string, chips: number | undefined) => {
  const gen = /^v\d+[a-z]*/.exec(accel)?.[0] ?? "";
  return chips !== undefined && Number.isSafeInteger(chips) && chips > 0 && HBM_PER_CHIP[gen]
    ? HBM_PER_CHIP[gen] * chips
    : undefined;
};

function useWorkloadRead<R>(
  w: T.WorkloadDetail,
  load: (id: string, s: AbortSignal) => Promise<R>,
  fallback: string,
  enabled = true,
) {
  const fn = useCallback((s: AbortSignal) => load(w.id, s), [load, w.id]);
  const res = useKeyedQuery(w.id, fn, fallback, { enabled, deps: [w] });
  return { data: res.data, error: res.errorMessage };
}

function useLogFollow(workloadId: string, followLogs?: WorkloadDetailPageProps["followLogs"]) {
  const [st, setSt] = useState(INIT_LOG);
  useEffect(() => setSt(INIT_LOG), [workloadId]);
  useEffect(() => {
    if (!st.following || !followLogs) return;
    const ctrl = new AbortController();
    setSt((s) => ({ ...INIT_LOG, following: s.following }));
    followLogs(
      {
        onRecord: (entry) =>
          setSt((s) => {
            const entries = [...s.entries, entry];
            const over = Math.max(0, entries.length - FOLLOW_LIMIT);
            return { ...s, entries: over ? entries.slice(over) : entries, droppedCount: s.droppedCount + over };
          }),
        onAttemptChanged: (attempt) =>
          setSt((s) => ({
            ...s,
            entries: [],
            droppedCount: 0,
            attemptNotice: `Attempt ${attempt} started. Output above belonged to the previous attempt.`,
          })),
        onConnectionChange: (connected) => setSt((s) => ({ ...s, connected })),
      },
      ctrl.signal,
    ).catch((e: unknown) => {
      if (!ctrl.signal.aborted) setSt((s) => ({ ...s, followError: errorMessageOf(e, "The log stream stopped") }));
    });
    return () => {
      ctrl.abort();
      setSt((s) => ({ ...s, connected: false }));
    };
  }, [st.following, followLogs, workloadId]);
  const { entries, ...rest } = st;
  return { entries, viewer: { ...rest, onToggleFollow: () => setSt((s) => ({ ...s, following: !s.following })) } };
}

function renderSpend(spend: T.WorkloadSpend | null, error: string | null) {
  if (error) return S.errCard(error, "Unable to total this run", { wrap: true });
  if (!spend) return S.note("Totalling this run…");
  if (!spend.leases) return S.note("This run has never held a lease, so it has not been charged for capacity.");
  const measured = Object.entries(spend.acceleratorHours)
    .filter(([, v]) => v > 0)
    .sort(([a], [b]) => a.localeCompare(b));
  const alt = spend.onDemandHourly === undefined ? undefined : spend.onDemandHourly * (measured[0]?.[1] ?? 0);
  const used = measured.length
    ? measured.map(([n, v]) => `${v.toFixed(1)} ${n.toUpperCase()}-hours`).join(", ")
    : "no accelerator hours settled";
  const cost = !spend.priced
    ? "Unknown - no pool this run used declares a unit price"
    : spend.settled === 0 && spend.reserved > 0
      ? `${formatSpend(spend.reserved)} reserved (active lease)`
      : formatSpend(spend.settled);
  const diff = alt !== undefined ? alt - spend.settled : 0;
  const saved =
    alt !== undefined && spend.priced
      ? `${formatSpend(diff)}${alt > 0 ? ` (${Math.round((diff / alt) * 100)}% less)` : ""}`
      : null;
  const cap = spend.shape ? (spend.capacityClass ? `${spend.shape}, ${spend.capacityClass}` : spend.shape) : null;
  return S.kvList(
    [
      ["Used", `${used} across ${S.plural(spend.leases, "lease")}`],
      ["Cost", cost],
      spend.reserved > 0 && ["Reserved", `${formatSpend(spend.reserved)} still held by unsettled leases`],
      [
        "On demand",
        alt === undefined ? `Unknown - ${spend.onDemandSource}` : `${formatSpend(alt)} (${spend.onDemandSource})`,
      ],
      Boolean(saved) && ["Saved", saved],
      Boolean(cap) && ["Capacity", cap],
    ],
    "definition-grid",
  );
}

function subscribeAuth(notify: () => void) {
  window.addEventListener(AUTH_CHANGED_EVENT, notify);
  return () => window.removeEventListener(AUTH_CHANGED_EVENT, notify);
}

export function WorkloadDetailPage(props: WorkloadDetailPageProps) {
  const { workload: w, onBack, onAction, canOperate, onOpenRun, onOpenWorkflow } = props;
  const revision = useSyncExternalStore(subscribeAuth, authRevision, authRevision);
  const [pendingAction, setPendingAction] = useState<"kick" | "cancel" | null>(null);
  const [tab, setTab] = useState<DetailTab>("overview");
  const [logsMounted, setLogsMounted] = useState(false);
  const [alertsMounted, setAlertsMounted] = useState(false);
  const [pipe, setPipe] = useState<PipelineVariant>("rail");
  const [copiedKey, copy] = S.useCopied(undefined, 1800);

  const isTerminal = TERMINAL.has(w.status);
  const { data: exp, error: expErr } = useWorkloadRead(
    w,
    props.loadExplanation,
    "Unable to explain this workload",
    !isTerminal,
  );
  const { data: spend, error: spendErr } = useWorkloadRead(w, props.loadCost, "Unable to total this run");
  const log = useLogFollow(w.id, props.followLogs);

  useEffect(() => setLogsMounted(false), [w.id]);
  useEffect(() => setPendingAction(null), [w.id, w.status, canOperate]);

  const copyBtn = (key: "id" | "cmd") => {
    const copied = copiedKey === key;
    const isId = key === "id";
    const label = isId ? "Copy workload ID" : "Copy command";
    return S.btn(null, () => copy(key, isId ? w.id : w.command), {
      v: "i",
      cls: isId ? "icon-button-small" : "code-copy",
      icon: copied ? Icon.Check : Icon.Clipboard,
      size: isId ? 12 : 15,
      aria: label,
      title: isId && copied ? "Copied workload ID" : label,
    });
  };

  const timeline = useMemo(() => {
    const parse = (v: string) => new Date(v).getTime();
    const sorted = [...w.timeline].sort((a, b) => {
      const lt = parse(a.timestamp);
      const rt = parse(b.timestamp);
      return Number.isFinite(lt) && Number.isFinite(rt) ? lt - rt : 0;
    });
    let prev: number | null = null;
    const rows = sorted.map((event) => {
      const at = parse(event.timestamp);
      const sec = prev === null || !Number.isFinite(at) ? null : Math.round((at - prev) / 1000);
      if (Number.isFinite(at)) prev = at;
      return { event, seconds: sec !== null && sec >= 0 ? sec : null };
    });
    const first = parse(sorted[0]?.timestamp ?? "");
    const last = parse(sorted[sorted.length - 1]?.timestamp ?? "");
    const span =
      Number.isFinite(first) && Number.isFinite(last) && last >= first
        ? `${sorted.length} transitions over ${fmtGap(Math.round((last - first) / 1000))}`
        : `${sorted.length} transitions`;
    return { rows, span };
  }, [w.timeline]);

  const { resources: res } = w;
  const hbm = hbmGb(res.accelerator ?? "", res.acceleratorCount);
  const sx = res.slices && res.slices > 1 ? ` × ${res.slices}` : "";
  const budgetTracked = w.budgetSpent !== undefined && w.budgetLimit !== undefined;
  const budgetPct = budgetTracked ? percent(w.budgetSpent!, w.budgetLimit!) : 0;
  const shownLogs = log.viewer.following ? log.entries : w.logs;
  const banReason = getCrossRegionTransferBanReason(w);
  const hasReclaim = Boolean(w.reclaimDeadlineAt && !isTerminal);
  const policyText = reclaimPolicyLabel(w.reclaimPolicy);
  const wfId = w.labels["eyvan.workflow_id"];
  const wfVer = w.labels["eyvan.workflow_version"];
  const wfMode = w.labels["eyvan.workflow_mode"];
  const placed = Boolean(
    exp &&
      !exp.placeable &&
      (exp.code === "not_pending" ||
        exp.state === "running" ||
        exp.state === "checkpointing" ||
        (exp.message ?? "").toLowerCase().includes("only pending workloads")),
  );
  const active = ACTIVE.has(w.status);
  const actions: Array<ActionBtn | false> = [
    Boolean(onOpenRun) && [
      "Open run",
      Icon.LineChart,
      "button-secondary",
      () => onOpenRun!(w.id),
      "Open tracked metrics and completions for this run",
    ],
    canOperate && w.status === "failed" && ["Retry", Icon.RefreshCw, "button-primary", () => onAction("retry")],
    canOperate && active && ["Checkpoint", Icon.HardDrive, "button-primary", () => onAction("checkpoint")],
  ];
  const dangerActions: Array<ActionBtn | false> = [
    canOperate &&
      active && [
        "Kick",
        Icon.Zap,
        "button-secondary button-danger-outline",
        () => setPendingAction("kick"),
        "Interrupt this attempt and let the job reschedule elsewhere",
      ],
    canOperate &&
      !NO_CANCEL.has(w.status) && [
        "Cancel",
        Icon.Ban,
        "button-secondary button-danger-outline",
        () => setPendingAction("cancel"),
      ],
  ];

  const reqText = `${formatAcceleratorRequest(res.accelerator, res.acceleratorCount, res.replicas)}${sx && !(res.replicas && res.replicas > 1) ? `${sx} slices` : ""}`;
  const labelEntries = Object.entries(w.labels);
  const admissionItems: S.KvRow[] = [
    ["Request", reqText, true],
    res.cpu > 0 && ["Host vCPUs", `${res.cpu}${sx}`],
    res.memoryGb > 0 && ["Host RAM", `${res.memoryGb} GB${sx}`],
    Boolean(res.accelerator) && ["Accelerator HBM", hbm === undefined ? "Unknown" : `${hbm} GB${sx}`],
    ["Topology", res.topology ?? "No strict constraint", true],
    ["Priority", w.priority],
    ["Submitted", formatDateTime(w.submittedAt)],
    ["Placement", w.cell ?? (isTerminal ? "Released" : "Pending"), true],
    ["Progress", w.progress === undefined ? "-" : `${w.progress}%`],
    ["Capacity lease", w.leaseId ?? "None held", true],
  ];
  const explainItems: S.KvRow[] = exp
    ? [
        [
          placed ? "Status" : "Placeable",
          placed ? "Placed" : exp.placeable ? "Yes" : "No",
          placed ? "text-positive" : exp.placeable ? "" : "text-critical",
        ],
        [
          "Reason",
          placed && w.cell
            ? `Assigned to ${w.cell} (${exp.message ?? "currently active"})`
            : (exp.message ?? exp.scheduling_reason ?? "None reported"),
        ],
        ["Cells considered", exp.considered_cell_count],
        ["Being provisioned", exp.provisioning_cell_ids.length || "None"],
        ...exp.cells.slice(0, 4).map((c): S.KvRow => [c.cell_id, c.reason, undefined, "monospace"]),
      ]
    : [];
  const runtimeItems: S.KvRow[] = [
    ["Checkpoint", w.checkpointUri ?? "No checkpoint", true],
    ["Attempt", w.attempt ?? "Unknown"],
    ["Reclaimed", w.preemptionCount ?? "Unknown"],
    ["Capacity lost", w.capacityLossCount ?? "Unknown"],
    Boolean(policyText) && ["Reclaim policy", policyText],
    Boolean(w.failureReason) && ["Failure", w.failureReason, "text-critical"],
    [
      "Labels",
      labelEntries.length === 0 ? (
        <span className="muted">None</span>
      ) : (
        labelEntries.map(([k, v]) => (
          <span className="label-chip" key={k}>
            {k}={v}
          </span>
        ))
      ),
    ],
  ];

  const tabs: S.TabItem<DetailTab>[] = [
    { id: "overview", label: "Overview" },
    { id: "timeline", label: `Timeline (${w.timeline.length})` },
    { id: "logs", label: `Logs (${shownLogs.length})` },
  ];
  if (props.watchAccess) tabs.push({ id: "alerts", label: "My alerts" });
  const activeTab = tab === "alerts" && !props.watchAccess ? "overview" : tab;
  const waitBanner = (bad: boolean, role: "alert" | "status", msg: ReactNode, age?: string) => (
    <div className={S.cx("detail-wait-banner", bad && "detail-wait-banner-bad")} role={role}>
      {S.ico(bad ? Icon.AlertTriangle : Icon.Loader2, 15, bad ? undefined : "spin")}
      <span className="detail-wait-message">{msg}</span>
      {age && <span className="detail-wait-age">{age}</span>}
    </div>
  );

  const cards: Array<CardSpec | false> = [
    ["Admission envelope", "What this shape occupies on a cell", S.kvList(admissionItems, "definition-grid"), true],
    !isTerminal && [
      "Placement verdict",
      "Why the scheduler did or did not place this",
      expErr
        ? S.errCard(expErr, "Unable to explain placement", { wrap: true })
        : exp
          ? S.kvList(explainItems, "definition-grid")
          : S.note("Asking the scheduler…"),
      true,
    ],
    [
      "What this run cost",
      "Measured hours, and the on-demand alternative",
      renderSpend(spend, spendErr),
      !budgetTracked,
    ],
    budgetTracked && [
      "Budget",
      "Workload-level spend guardrail",
      <>
        <div className="large-budget-value">
          <strong>{formatMoney(w.budgetSpent!)}</strong>
          <span>of {formatMoney(w.budgetLimit!)}</span>
        </div>
        {S.progress(budgetPct, "Workload budget utilization", budgetPct > 90 ? "red" : "accent")}
        <div className="resource-row-detail">
          <span>{budgetPct}% consumed</span>
          <span>{formatMoney(w.budgetLimit! - w.budgetSpent!)} remaining</span>
        </div>
      </>,
    ],
    [
      "Allocation",
      "Committed hosts and failure domains",
      w.allocation.length === 0 ? (
        <p className="panel-note">No hosts currently allocated.</p>
      ) : (
        <ul className="detail-hosts">
          {w.allocation.map((a, i) => (
            <li key={`${a.host}-${i}`}>
              <strong className="monospace" title={a.host}>
                {a.host}
              </strong>
              <span>{a.rack}</span>
              <span>{a.resource}</span>
              {S.badge(a.state, ALLOC_TONE[a.state as keyof typeof ALLOC_TONE] ?? "revoking", false, false)}
            </li>
          ))}
        </ul>
      ),
      true,
    ],
    [
      "Runtime",
      "Entrypoint and durable state",
      <>
        <div className="code-block">
          <code>{w.command}</code>
          {copyBtn("cmd")}
        </div>
        {S.kvList(runtimeItems, "runtime-list")}
      </>,
      true,
    ],
  ];

  return (
    <div className="page-stack">
      {pendingAction && canOperate && (
        <ConfirmDialog
          open
          title={pendingAction === "kick" ? "Interrupt this attempt?" : "Cancel this workload?"}
          consequence={
            <>
              <strong>{w.name}</strong> <code>{w.id}</code>
              <p>
                {pendingAction === "kick"
                  ? "The current attempt will stop. Eyvan can reschedule the workload elsewhere."
                  : "Eyvan will stop the workload and remove it from the queue."}
              </p>
            </>
          }
          cancelLabel="Go back"
          confirmLabel={pendingAction === "kick" ? "Interrupt attempt" : "Cancel workload"}
          onCancel={() => setPendingAction(null)}
          onConfirm={() => {
            setPendingAction(null);
            onAction(pendingAction);
          }}
        />
      )}
      <div className="detail-heading">
        <div className="detail-title-row">
          {S.btn(null, onBack, {
            v: "i",
            cls: "icon-button-bordered",
            icon: Icon.ArrowLeft,
            size: 15,
            tip: "Back to workloads",
          })}
          <div>
            <div className="detail-title-with-status">
              <h2>{w.name}</h2>
              {S.badge(w.status, w.status, true)}
            </div>
            <p className="inline-meta-row">
              <span className="monospace">{w.id}</span>
              {copyBtn("id")}
              <span>Project {w.project}</span>
              <span>Submitted by {w.user}</span>
            </p>
          </div>
        </div>
        {(canOperate || onOpenRun) && (
          <div className="detail-actions">
            {[actions, dangerActions].map((group, gi) =>
              group.some(Boolean) ? (
                <div key={gi} className={gi ? "detail-actions-danger" : "detail-actions-main"}>
                  {group.map(
                    (a) =>
                      a &&
                      S.btn(a[0], a[3], {
                        v: "r",
                        cls: `button ${a[2]}`,
                        icon: a[1],
                        size: 14,
                        title: a[4],
                        key: a[0],
                      }),
                  )}
                </div>
              ) : null,
            )}
          </div>
        )}
      </div>

      {wfId && (
        <div className="wf-origin-banner" data-testid="workload-workflow-origin">
          {S.ico(Icon.Workflow, 14)}
          <span>
            Launched from EasyDeL Workflow <strong className="monospace">{wfId}</strong>
            {wfVer && <span className="wf-pill wf-pill-flow">v{wfVer}</span>}
            {wfMode && <span className="wf-pill wf-pill-model">{wfMode}</span>}
          </span>
          {onOpenWorkflow &&
            S.uiBtn(null, "Inspect or rerun workflow", () => onOpenWorkflow(wfId), "secondary", {
              cls: "wf-mini-btn",
              after: Icon.ArrowRight,
            })}
        </div>
      )}

      {banReason && (
        <div className="policy-ban-banner" role="alert" data-testid="cross-region-ban-banner">
          <span className="policy-ban-banner-icon" aria-hidden="true">
            {S.ico(Icon.ShieldAlert, 16)}
          </span>
          <div className="policy-ban-banner-copy">
            <div className="policy-ban-banner-header">
              <strong className="policy-ban-banner-headline">
                {isCrossRegionTransferBanReason(w.failureReason)
                  ? "Killed & banned: Cross-region GCS transfer blocked"
                  : "Dispatch blocked: Cross-region GCS transfer banned"}
              </strong>
              {S.badge("Policy ban", "critical", true, false)}
            </div>
            <p className="policy-ban-banner-detail">{formatCrossRegionBanDetail(banReason)}</p>
            <p className="policy-ban-banner-tip">
              Tip: Use same-region storage via <code className="monospace">eyvan.storage_path()</code> to keep reads and
              checkpoints in your TPU&apos;s region, or ask a project admin to allowlist the bucket.
            </p>
          </div>
        </div>
      )}

      {hasReclaim && w.reclaimDeadlineAt && (
        <ReclaimBanner
          deadlineAt={w.reclaimDeadlineAt}
          requestedBy={w.reclaimRequestedBy}
          policy={w.reclaimPolicy}
          role={w.status === "queued" || w.status === "planning" ? "waiting" : "victim"}
          reason={w.queueReason}
          graceSeconds={w.checkpointGraceSeconds}
        />
      )}
      {w.status === "failed" &&
        w.failureReason &&
        !banReason &&
        waitBanner(
          true,
          "alert",
          <>
            <strong>Failure reason:</strong> {w.failureReason}
          </>,
        )}
      {w.queueReason &&
        WAITING.has(w.status) &&
        !hasReclaim &&
        !banReason &&
        waitBanner(
          w.status === "failed" || w.status === "preempting",
          "status",
          /^waiting\b/i.test(w.queueReason) ? w.queueReason : `Waiting: ${w.queueReason}`,
          w.submittedAt ? `waited ${formatWaited(w.submittedAt)}` : undefined,
        )}

      <S.Panel
        className="pipeline-panel"
        title="Dispatch pipeline"
        subtitle={<p className="pipeline-caption">{pipelineCaption(w.status, w.phase)}</p>}
        actions={S.segmented("Pipeline strip treatment", pipe, setPipe, PIPES)}
      >
        <StagePipeline status={w.status} phase={w.phase} timeline={w.timeline} variant={pipe} />
      </S.Panel>

      {S.segTabs(
        "Workload detail sections",
        activeTab,
        (next) => {
          setTab(next);
          if (next === "logs") setLogsMounted(true);
          if (next === "alerts") setAlertsMounted(true);
        },
        tabs,
        "tabs",
        "tab-active",
      )}

      {alertsMounted && props.watchAccess && (
        <div hidden={tab !== "alerts"}>
          <PersonalWatches {...props.watchAccess} orgId={w.org} projectId={w.project} workloadId={w.id} />
        </div>
      )}

      {activeTab === "overview" && (
        <S.Panel className="detail-body" ariaLabel="Workload details">
          {cards.map((c) => {
            if (!c) return null;
            const [title, subtitle, body, wide] = c;
            return (
              <section key={title} className={S.cx("detail-block", wide && "detail-block-wide")}>
                <header className="detail-block-head">
                  <h3>{title}</h3>
                  <p>{subtitle}</p>
                </header>
                {body}
              </section>
            );
          })}
        </S.Panel>
      )}

      {activeTab === "overview" && (
        <DeviceMetricsPanel
          key={JSON.stringify([revision, props.watchAccess?.subject, w.org, w.project, w.id, w.attempt])}
          workloadId={w.id}
          attempt={w.attempt}
          loadMetrics={props.watchAccess?.client.getWorkloadDeviceMetrics}
          guard={props.watchAccess?.guard}
        />
      )}

      {tab === "timeline" && (
        <S.Panel
          className="timeline-panel"
          title="Lifecycle timeline"
          subtitle="Each row carries the gap since the previous transition"
          actions={<span className="timeline-span">{timeline.span}</span>}
        >
          {S.emptyOr(
            timeline.rows,
            "No lifecycle events yet",
            "Transitions will appear here as the workload is scheduled, started, and checkpointed.",
            (rows) => (
              <ol className="timeline-list">
                {rows.map(({ event, seconds }) =>
                  S.timelineItem(
                    event.id,
                    event.severity,
                    event.timestamp,
                    <>
                      <span className="timeline-heading">
                        <strong>{event.title}</strong>
                        {seconds !== null && seconds > 0 && (
                          <span className={S.cx("timeline-gap", seconds > HEAVY_GAP_S && "timeline-gap-heavy")}>
                            +{fmtGap(seconds)}
                          </span>
                        )}
                      </span>
                      <p>{event.detail}</p>
                      {event.actor && <small>{event.actor}</small>}
                    </>,
                  ),
                )}
              </ol>
            ),
          )}
        </S.Panel>
      )}

      {(tab === "logs" || logsMounted) && (
        <div hidden={tab !== "logs"}>
          <LogViewer
            entries={shownLogs}
            workloadId={w.id}
            followAvailable={Boolean(props.followLogs)}
            bufferLimit={FOLLOW_LIMIT}
            {...log.viewer}
          />
        </div>
      )}
    </div>
  );
}
