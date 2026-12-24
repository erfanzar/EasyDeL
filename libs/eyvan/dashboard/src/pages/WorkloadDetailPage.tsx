// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Icon from "lucide-react";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";

import type { EyvanApiClient } from "../api/client";
import { AUTH_CHANGED_EVENT, authRevision } from "../auth/oidc";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { LogViewer } from "../components/LogViewer";
import { ReclaimBanner, reclaimPolicyLabel } from "../components/ReclaimBanner";
import { StagePipeline, chronological, pipelineCaption, type PipelineVariant } from "../components/StagePipeline";
import * as S from "../components/ui";
import {
  formatCrossRegionBanDetail,
  getCrossRegionTransferBanReason,
  isCrossRegionTransferBanReason,
} from "../lib/crossRegionPolicy";
import { formatDateTime, formatHardware, formatMoney, formatSpend, percent, titleCase } from "../lib/format";
import { eventLabel, isSystemLabel } from "../lib/status";
import { errorMessageOf, useKeyedQuery } from "../lib/usePolledResource";
import type * as T from "../types";
import { DeviceMetricsPanel } from "./DeviceMetricsPanel";
import { PersonalWatches, type WatchAccess } from "./PersonalWatches";
import { WorkloadCommand } from "./WorkloadCommand";
import { WorkloadWaiting, deliveryProblem } from "./WorkloadWaiting";

type DetailTab = "overview" | "timeline" | "logs" | "alerts";
type ActionKind = "cancel" | "checkpoint" | "retry" | "kick";
type ActionBtn = readonly [string, Icon.LucideIcon, string, () => void, string?];

const PIPES: ReadonlyArray<readonly [PipelineVariant, string, string]> = [
  ["rail", "Steps", "Where this workload is"],
  ["bar", "Durations", "How long each step took"],
];
const HEAVY_GAP_S = 600;
const FOLLOW_LIMIT = 2_000;
const TERMINAL = new Set(["succeeded", "failed", "cancelled", "completed"]);
const WAITING = new Set(["queued", "planning", "provisioning"]);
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
  /** Find the tracked run this workload logged, or null. "Open run" shows only once a run is known to exist. */
  findRun?: (workloadId: string, signal: AbortSignal) => Promise<string | null>;
  loadWorkflowName?: (workflowId: string, signal: AbortSignal) => Promise<string>;
  /** Open the submit dialog filled in from this workload. */
  onChangeAndResubmit?: (workload: T.WorkloadDetail) => void;
  /** Load the workload again after its events or logs failed to load. */
  onReload?: () => void;
  onOpenWorkflow?: (workflowId: string) => void;
}

const fmtGap = (seconds: number) => {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const r = seconds % 60;
  return h > 0 ? `${h}h ${m}m ${r}s` : m > 0 ? `${m}m ${r}s` : `${r}s`;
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
  const [tries, setTries] = useState(0);
  const fn = useCallback((s: AbortSignal) => load(w.id, s), [load, w.id]);
  const res = useKeyedQuery(w.id, fn, fallback, { enabled, deps: [w, tries] });
  return { data: res.data, error: res.errorMessage, retry: () => setTries((n) => n + 1) };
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

function renderSpend(spend: T.WorkloadSpend | null, error: string | null, ended: boolean, retry: () => void) {
  if (error) return S.errCard(error, "Couldn't load the cost", { compact: true, retry });
  if (!spend) return S.note("Adding up the cost…");
  if (!spend.leases) return S.note("This workload has never held a lease, so it has not been charged for capacity.");
  const measured = Object.entries(spend.acceleratorHours)
    .filter(([, v]) => v > 0)
    .sort(([a], [b]) => a.localeCompare(b));
  const used = measured.length
    ? measured.map(([n, v]) => `${v.toFixed(1)} ${n.toUpperCase()}-hours`).join(", ")
    : "No accelerator hours recorded yet";
  const cap = [spend.shape, spend.capacityClass?.replaceAll("_", " ")].filter(Boolean).join(", ");
  const usage: S.KvRow[] = [
    ["Used", `${used} across ${S.plural(spend.leases, "lease")}`],
    Boolean(cap) && ["Capacity", cap],
  ];
  // Until every lease is settled the bill is unfinished, so comparing it with on demand invents a saving.
  if (!ended || spend.reserved > 0)
    return S.kvList(
      [
        ["Reserved so far", spend.priced ? formatSpend(spend.reserved) : "No price set"],
        spend.priced && spend.settled > 0 && ["Already charged", formatSpend(spend.settled)],
        ...usage,
      ],
      "definition-grid",
    );
  const onDemand = spend.onDemandHourly === undefined ? undefined : spend.onDemandHourly * (measured[0]?.[1] ?? 0);
  const saved = onDemand !== undefined && spend.priced ? onDemand - spend.settled : 0;
  const source = spend.onDemandSource.replace(/; pass --.*$/, "");
  return S.kvList(
    [
      ["Cost", spend.priced ? formatSpend(spend.settled) : "No price set"],
      (spend.priced || onDemand !== undefined) && [
        "On demand",
        onDemand === undefined ? `Unknown: ${source}` : `${formatSpend(onDemand)} (${source})`,
      ],
      onDemand !== undefined &&
        saved > 0 && ["Saved", `${formatSpend(saved)} (${Math.round((saved / onDemand) * 100)}% less)`],
      ...usage,
    ],
    "definition-grid",
  );
}

function subscribeAuth(notify: () => void) {
  window.addEventListener(AUTH_CHANGED_EVENT, notify);
  return () => window.removeEventListener(AUTH_CHANGED_EVENT, notify);
}

export function WorkloadDetailPage(props: WorkloadDetailPageProps) {
  const { workload: w, onBack, onAction, canOperate, onOpenRun, onOpenWorkflow, findRun } = props;
  const { onChangeAndResubmit, onReload } = props;
  const revision = useSyncExternalStore(subscribeAuth, authRevision, authRevision);
  const [pendingAction, setPendingAction] = useState<"kick" | "cancel" | null>(null);
  const [tab, setTab] = useState<DetailTab>("overview");
  const [logsMounted, setLogsMounted] = useState(false);
  const [alertsMounted, setAlertsMounted] = useState(false);
  const [pipe, setPipe] = useState<PipelineVariant>("rail");
  const [copiedKey, copy] = S.useCopied(undefined, 1800);

  const isTerminal = TERMINAL.has(w.status);
  const waiting = WAITING.has(w.status);
  const explained = useWorkloadRead(w, props.loadExplanation, "Unable to explain this workload", !isTerminal);
  const cost = useWorkloadRead(w, props.loadCost, "Unable to total this workload");
  const loadRun = useCallback(
    (s: AbortSignal) => (findRun ? findRun(w.id, s) : Promise.resolve(null)),
    [findRun, w.id],
  );
  const { data: runId } = useKeyedQuery(w.id, loadRun, "Unable to look for a run", {
    enabled: Boolean(onOpenRun && findRun) && w.status !== "queued",
    deps: [isTerminal ? w.status : w],
  });
  const log = useLogFollow(w.id, props.followLogs);

  useEffect(() => setLogsMounted(false), [w.id]);
  // Before paint: a later reset could close a confirmation opened as soon as the page appeared.
  useLayoutEffect(() => setPendingAction(null), [w.id, w.status, canOperate]);

  const timeline = useMemo(() => {
    let prev: number | null = null;
    const rows = chronological(w.timeline).map((event) => {
      const at = Date.parse(event.timestamp);
      const sec = prev === null || !Number.isFinite(at) ? null : Math.round((at - prev) / 1000);
      if (Number.isFinite(at)) prev = at;
      return { event, seconds: sec !== null && sec >= 0 ? sec : null };
    });
    const first = Date.parse(rows[0]?.event.timestamp ?? "");
    const last = Date.parse(rows[rows.length - 1]?.event.timestamp ?? "");
    const count = S.plural(rows.length, "event");
    return { rows, span: last > first ? `${count} over ${fmtGap(Math.round((last - first) / 1000))}` : count };
  }, [w.timeline]);

  const { resources: res } = w;
  const hardware = formatHardware(res);
  const hbm = hbmGb(res.accelerator ?? "", res.acceleratorCount);
  const sx = res.slices && res.slices > 1 ? ` × ${res.slices}` : "";
  const shownLogs = log.viewer.following ? log.entries : w.logs;
  const banReason = getCrossRegionTransferBanReason(w);
  const hasReclaim = Boolean(w.reclaimDeadlineAt && !isTerminal);
  const policyText = reclaimPolicyLabel(w.reclaimPolicy);
  const active = ACTIVE.has(w.status);
  const openRun = onOpenRun && runId ? () => onOpenRun(runId) : undefined;
  const workflowId = w.labels["eyvan.workflow_id"];
  const resubmit = waiting && w.resubmit && onChangeAndResubmit ? () => onChangeAndResubmit(w) : undefined;
  const changeWorkflow =
    waiting && workflowId && onChangeAndResubmit && onOpenWorkflow ? () => onOpenWorkflow(workflowId) : undefined;
  const undelivered = isTerminal ? null : deliveryProblem(explained.data);
  const actions: Array<ActionBtn | false> = [
    resubmit !== undefined && [
      "Change and resubmit",
      Icon.Pencil,
      "button-primary",
      resubmit,
      "Open the submit form with this workload's settings",
    ],
    changeWorkflow !== undefined && [
      "Change in workflow",
      Icon.Pencil,
      "button-primary",
      changeWorkflow,
      "Edit the workflow that launched this workload, then launch it again",
    ],
    canOperate && w.status === "failed" && ["Retry", Icon.RefreshCw, "button-primary", () => onAction("retry")],
    openRun !== undefined && [
      "Open run",
      Icon.LineChart,
      w.status === "failed" ? "button-secondary" : "button-primary",
      openRun,
      "Open the metrics this workload logged",
    ],
    canOperate && active && ["Checkpoint", Icon.HardDrive, "button-secondary", () => onAction("checkpoint")],
  ];
  const dangerActions: Array<ActionBtn | false> = [
    canOperate &&
      active && [
        "Restart elsewhere",
        Icon.Zap,
        "button-secondary button-danger-outline",
        () => setPendingAction("kick"),
        "Stop this attempt and let the job start again on another cell",
      ],
    canOperate &&
      !NO_CANCEL.has(w.status) && [
        "Cancel",
        Icon.Ban,
        "button-secondary button-danger-outline",
        () => setPendingAction("cancel"),
      ],
  ];
  const actionGroups = [actions, dangerActions].filter((group) => group.some(Boolean));

  const tabs: S.TabItem<DetailTab>[] = [
    { id: "overview", label: "Overview" },
    { id: "timeline", label: w.timelineError ? "Timeline" : `Timeline (${w.timeline.length})` },
    { id: "logs", label: w.logsError && !log.viewer.following ? "Logs" : `Logs (${shownLogs.length})` },
  ];
  if (props.watchAccess) tabs.push({ id: "alerts", label: "Alerts" });
  const activeTab = tab === "alerts" && !props.watchAccess ? "overview" : tab;
  const banner = (role: "alert" | "status", msg: ReactNode) => (
    <div className={S.cx("detail-wait-banner", role === "alert" && "detail-wait-banner-bad")} role={role}>
      {S.ico(role === "alert" ? Icon.AlertTriangle : Icon.Loader2, 15, role === "alert" ? undefined : "spin")}
      <span className="detail-wait-message">{msg}</span>
    </div>
  );
  const block = (title: string, body: ReactNode, half = false) => (
    <section key={title} className={S.cx("detail-block", !half && "detail-block-wide")}>
      <header className="detail-block-head">
        <h3>{title}</h3>
      </header>
      {body}
    </section>
  );

  const hardwareBlock = block(
    "Requested hardware",
    S.kvList(
      [
        ["Request", hardware.chips ? `${hardware.label}, ${S.plural(hardware.chips, "chip")}` : hardware.label],
        w.workersReady && ["Workers ready", `${w.workersReady.ready} of ${w.workersReady.total}`],
        ["Placement", w.cell ?? (isTerminal ? "Released" : "Not placed yet"), Boolean(w.cell)],
        res.cpu > 0 && ["Host vCPUs", `${res.cpu}${sx}`],
        res.memoryGb > 0 && ["Host RAM", `${res.memoryGb} GB${sx}`],
        Boolean(res.accelerator) && ["Accelerator HBM", hbm === undefined ? "Unknown" : `${hbm} GB${sx}`],
        Boolean(res.topology) && ["Topology", res.topology],
        ["Priority", titleCase(w.priority)],
        ["Submitted", formatDateTime(w.submittedAt)],
      ],
      "definition-grid",
    ),
  );
  const hostsBlock =
    (active || w.allocation.length > 0) &&
    block(
      isTerminal ? "Where it ran" : "Where it's running",
      w.allocation.length === 0 ? (
        <p className="panel-note">No hosts are reported for this workload.</p>
      ) : (
        <ul className="detail-hosts">
          {w.allocation.map((a, i) => (
            <li key={`${a.host}-${i}`}>
              <strong className="monospace" title={a.host}>
                {a.host}
              </strong>
              <span>{a.rack}</span>
              <span>{a.resource}</span>
              {!isTerminal &&
                S.badge(a.state, ALLOC_TONE[a.state as keyof typeof ALLOC_TONE] ?? "revoking", false, false)}
            </li>
          ))}
        </ul>
      ),
    );
  const { budgetSpent, budgetLimit } = w;
  const hasBudget = budgetSpent !== undefined && budgetLimit !== undefined;
  const budgetPct = hasBudget ? percent(budgetSpent, budgetLimit) : 0;
  const costBlocks = [
    block("Workload cost", renderSpend(cost.data, cost.error, isTerminal, cost.retry), hasBudget),
    hasBudget &&
      block(
        "Budget used",
        <>
          <div className="large-budget-value">
            <strong>{formatMoney(budgetSpent)}</strong>
            <span>of {formatMoney(budgetLimit)}</span>
          </div>
          {S.progress(budgetPct, "Workload budget utilization", budgetPct > 90 ? "red" : "accent")}
          <div className="resource-row-detail">
            <span>{budgetPct}% used</span>
            <span>{formatMoney(budgetLimit - budgetSpent)} left</span>
          </div>
        </>,
        true,
      ),
  ];
  const commandBlock = block(
    "Command",
    <WorkloadCommand
      key={w.id}
      workload={w}
      loadWorkflowName={props.loadWorkflowName}
      onOpenWorkflow={onOpenWorkflow}
    />,
  );
  const labels = Object.entries(w.labels);
  const ownLabels = labels.filter(([k]) => !isSystemLabel(k));
  const systemLabels = labels.filter(([k]) => isSystemLabel(k));
  const detailsBlock = block(
    "Details",
    <>
      {S.kvList(
        [
          ["Checkpoint", w.checkpointUri ?? "No checkpoint", Boolean(w.checkpointUri)],
          ["Attempt", w.attempt ?? "Unknown"],
          ["Times preempted", w.preemptionCount ?? "Unknown"],
          ["Times capacity was lost", w.capacityLossCount ?? "Unknown"],
          Boolean(policyText) && ["If reclaimed", policyText],
          ["Lease", w.leaseId ?? "None held", Boolean(w.leaseId)],
          w.status !== "failed" && Boolean(w.failureReason) && ["Failure", w.failureReason, "text-critical"],
          ownLabels.length > 0 && [
            "Labels",
            ownLabels.map(([k, v]) => (
              <span className="label-chip" key={k}>
                {k}={v}
              </span>
            )),
          ],
        ],
        "runtime-list",
      )}
      {systemLabels.length > 0 && (
        <details className="system-labels">
          <summary>System labels</summary>
          {S.kvList(
            systemLabels.map(([k, v]): S.KvRow => [k, v, true, "monospace"]),
            "runtime-list",
          )}
        </details>
      )}
    </>,
  );

  const pipelineSource = { status: w.status, phase: w.phase, timeline: w.timeline, startedAt: w.startedAt };
  const pipelinePanel = (
    <S.Panel
      className="pipeline-panel"
      title="Dispatch pipeline"
      subtitle={<p className="pipeline-caption">{pipelineCaption(pipelineSource, Boolean(w.timelineError))}</p>}
      actions={S.segmented("Pipeline view", pipe, setPipe, PIPES)}
    >
      <StagePipeline {...pipelineSource} variant={pipe} />
    </S.Panel>
  );
  const devicePanel = (
    <DeviceMetricsPanel
      key={JSON.stringify([revision, props.watchAccess?.subject, w.org, w.project, w.id, w.attempt])}
      workloadId={w.id}
      attempt={w.attempt}
      loadMetrics={props.watchAccess?.client.getWorkloadDeviceMetrics}
      guard={props.watchAccess?.guard}
    />
  );
  const detailBody = (blocks: ReactNode) => (
    <S.Panel className="detail-body" ariaLabel="Workload details">
      {blocks}
    </S.Panel>
  );
  const overview = waiting ? (
    <>
      <WorkloadWaiting
        workload={w}
        explanation={explained.data}
        error={explained.error}
        onRetry={explained.retry}
        reasonShownAbove={Boolean(banReason || hasReclaim)}
      />
      {pipelinePanel}
      {detailBody([hardwareBlock, commandBlock, costBlocks, detailsBlock])}
    </>
  ) : isTerminal ? (
    <>
      {pipelinePanel}
      {detailBody([costBlocks, commandBlock, hostsBlock, hardwareBlock, detailsBlock])}
      {devicePanel}
    </>
  ) : (
    <>
      {pipelinePanel}
      {devicePanel}
      {detailBody([hostsBlock, costBlocks, commandBlock, hardwareBlock, detailsBlock])}
    </>
  );

  return (
    <div className="page-stack workload-detail">
      {pendingAction && canOperate && (
        <ConfirmDialog
          open
          title={pendingAction === "kick" ? "Restart this workload elsewhere?" : "Cancel this workload?"}
          consequence={
            <>
              <strong>{w.name}</strong> <code>{w.id}</code>
              <p>
                {pendingAction === "kick"
                  ? "The current attempt will stop. Eyvan puts the workload back in the queue to run on another cell."
                  : "Eyvan will stop the workload and remove it from the queue."}
              </p>
            </>
          }
          cancelLabel="Go back"
          confirmLabel={pendingAction === "kick" ? "Restart elsewhere" : "Cancel workload"}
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
              {S.statusPill(w.status, w.phase === "cancelling" ? "Cancelling" : titleCase(w.status), { chip: true })}
            </div>
            <p className="inline-meta-row">
              <span className="monospace">{w.id}</span>
              {S.btn(null, () => copy("id", w.id), {
                v: "i",
                cls: "icon-button-small",
                icon: copiedKey === "id" ? Icon.Check : Icon.Clipboard,
                aria: "Copy workload ID",
                title: copiedKey === "id" ? "Copied workload ID" : "Copy workload ID",
              })}
              <span>Project {w.project}</span>
              <span>Submitted by {w.user}</span>
            </p>
          </div>
        </div>
        {actionGroups.length > 0 && (
          <div className="detail-actions">
            {actionGroups.map((group) => (
              <div
                key={group === dangerActions ? "danger" : "main"}
                className={group === dangerActions ? "detail-actions-danger" : "detail-actions-main"}
              >
                {group.map(
                  (a) =>
                    a &&
                    S.btn(a[0], a[3], { v: "r", cls: `button ${a[2]}`, icon: a[1], size: 14, title: a[4], key: a[0] }),
                )}
              </div>
            ))}
          </div>
        )}
      </div>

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
        banner(
          "alert",
          <>
            <strong>Failure reason:</strong> {w.failureReason}
          </>,
        )}
      {undelivered && banner("alert", undelivered)}
      {!waiting &&
        !isTerminal &&
        S.errCard(explained.error, "Couldn't check whether commands are reaching this workload", {
          compact: true,
          retry: explained.retry,
        })}
      {w.status === "preempting" && w.queueReason && !hasReclaim && !banReason && banner("status", w.queueReason)}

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

      {activeTab === "overview" && overview}

      {tab === "timeline" && (
        <S.Panel
          className="timeline-panel"
          title="Timeline"
          subtitle="Oldest first, with the time since the event before"
          actions={w.timelineError ? undefined : <span className="timeline-span">{timeline.span}</span>}
        >
          {S.errCard(w.timelineError, "Couldn't load the timeline", {
            title: "Couldn't load the timeline",
            wrap: true,
            retry: onReload,
          }) ??
            S.emptyOr(
              timeline.rows,
              "No events yet",
              "Events appear here as the workload is scheduled, started and checkpointed.",
              (rows) => (
                <ol className="timeline-list">
                  {rows.map(({ event, seconds }) =>
                    S.timelineItem(
                      event.id,
                      event.severity,
                      event.timestamp,
                      <>
                        <span className="timeline-heading">
                          <strong title={event.title}>
                            {/^[a-z]+\.[a-z_.]+$/.test(event.title) ? eventLabel(event.title) : event.title}
                          </strong>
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
            loadError={w.logsError}
            onRetryLoad={onReload}
            {...log.viewer}
          />
        </div>
      )}
    </div>
  );
}
