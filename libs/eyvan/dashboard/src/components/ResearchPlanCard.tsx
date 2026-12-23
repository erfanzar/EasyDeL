// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { FlaskConical } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { formatChipHours, formatDateTime, formatDurationSeconds } from "../lib/format";
import { useVisibilityPolling } from "../lib/usePolledResource";
import { routeHash } from "../routing";
import type {
  ResearchBudget,
  ResearchPlanState,
  ResearchPlanSummary,
  ResearchStopReceipt,
  ResearchStopResult,
} from "../types";
import * as U from "./ui";

export const ACTIVE_PLAN_REFRESH_MS = 5_000;
export const DEFAULT_MAX_RESEARCH_ROUNDS = 20;
export const ACTIVE_PLAN_STATES: ReadonlySet<ResearchPlanState> = new Set(["approved", "running", "stopping"]);

const STATE_META: Record<ResearchPlanState, { tone: string; label: string }> = {
  proposed: { tone: "planning", label: "proposed" },
  approved: { tone: "activating", label: "approved" },
  running: { tone: "running", label: "running" },
  stopping: { tone: "draining", label: "stopping" },
  finished: { tone: "completed", label: "finished" },
  stopped: { tone: "cancelled", label: "stopped" },
  failed: { tone: "failed", label: "failed" },
  over_budget: { tone: "expired", label: "over budget" },
};

export const planStateLabel = (state: string): string => STATE_META[state as ResearchPlanState]?.label ?? state;

const STOP_LABELS: Record<string, string> = {
  failed: "Failed",
  over_budget: "Over budget",
  stopping: "Stopping",
};
export const stopReasonLabel = (state: string): string => STOP_LABELS[state] ?? "Stopped";

export function isOlderReading(next: ResearchPlanSummary, shown: ResearchPlanSummary): boolean {
  if (next.id !== shown.id) return false;
  const a = next.updated_at ? Date.parse(next.updated_at) : Number.NaN;
  const b = shown.updated_at ? Date.parse(shown.updated_at) : Number.NaN;
  return Number.isFinite(a) && Number.isFinite(b) && a < b;
}

export const ResearchStateBadge = ({ state }: { state: string }) =>
  U.statusPill(STATE_META[state as ResearchPlanState]?.tone ?? "unknown", planStateLabel(state), {
    testId: "research-state",
  });

export function ResearchStopNotice({ receipt, dock = false }: { receipt: ResearchStopReceipt; dock?: boolean }) {
  return (
    <div
      role="status"
      className={dock ? "dock-card dock-card-plan" : undefined}
      data-testid={dock ? "assistant-plan" : undefined}
    >
      Stop receipt for <bdi>{receipt.id}</bdi> <ResearchStateBadge state={receipt.state} /> Plan details unavailable.
    </div>
  );
}

export const budgetLimits = (budget: ResearchBudget): string[] => [
  U.plural(budget.max_jobs, "job"),
  formatChipHours(budget.max_chip_hours),
  formatDurationSeconds(budget.max_wall_seconds),
  budget.max_rounds == null
    ? `up to ${DEFAULT_MAX_RESEARCH_ROUNDS} rounds (default)`
    : U.plural(budget.max_rounds, "round"),
  ...(budget.max_cost_usd == null ? [] : [`$${budget.max_cost_usd} USD ceiling`]),
];
export const budgetSummary = (budget: ResearchBudget): string => budgetLimits(budget).join(" · ");

type ActionKind = "approve" | "stop" | "withdraw";
type ActionStatus = "idle" | `confirm-${ActionKind}` | `pending-${ActionKind}`;

const ACTION_COPY: Record<ActionKind, readonly [string, string, string, string]> = {
  approve: ["Approving…", "The plan was not approved", "Confirm approve", "button-primary"],
  stop: ["Stopping…", "The plan was not stopped", "Confirm stop", "button-danger"],
  withdraw: ["Withdrawing…", "The plan was not withdrawn", "Confirm withdraw", "button-danger"],
};

export interface PlanActionsProps<T extends ResearchPlanSummary> {
  plan: T;
  canApprove: boolean;
  canStop: boolean;
  approve?: (planId: string) => Promise<T>;
  stop: (planId: string) => Promise<ResearchStopResult<T>>;
  onUpdated: (plan: ResearchStopResult<T>) => void;
  reviewable?: boolean;
  onActionStart?: () => void;
}

export function PlanActions<T extends ResearchPlanSummary>({
  plan,
  canApprove,
  canStop,
  approve,
  stop,
  onUpdated,
  reviewable = false,
  onActionStart,
}: PlanActionsProps<T>) {
  const [status, setStatus] = useState<ActionStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  const proposed = plan.state === "proposed";
  // An acknowledgement belongs to one detail response, even if a replacement
  // has the same ID and timestamp. Never reset a pending request on a refresh.
  const [reviewedPlan, setReviewedPlan] = useState<T | null>(null);
  const reviewed = reviewable && reviewedPlan === plan;
  if (reviewedPlan && !reviewed) {
    setReviewedPlan(null);
    if (status === "confirm-approve") setStatus("idle");
  }

  useEffect(() => {
    if (status.startsWith("confirm-")) confirmRef.current?.focus();
  }, [status]);

  const ask = (kind: ActionKind) => {
    setError(null);
    setStatus(`confirm-${kind}`);
  };
  const run = async (kind: ActionKind) => {
    const action = kind === "approve" ? (proposed && canApprove && reviewed ? approve : undefined) : stop;
    if (!action) return;
    setStatus(`pending-${kind}`);
    setError(null);
    onActionStart?.();
    try {
      const updated = await action(plan.id);
      if (updated.id !== plan.id || (kind === "approve" && !("budget" in updated))) {
        throw new Error("The requested research plan was not returned.");
      }
      onUpdated(updated);
      setStatus("idle");
    } catch (failure) {
      setStatus("idle");
      setError(errorMessage(failure, ACTION_COPY[kind][1]));
    }
  };

  const confirmKind = status.startsWith("confirm-") ? (status.slice(8) as ActionKind) : null;
  const pendingKind = status.startsWith("pending-") ? (status.slice(8) as ActionKind) : null;
  const confirmText =
    confirmKind === "approve"
      ? `Approve and start it? The plane submits up to ${U.plural(plan.budget.max_jobs, "job")} in ${plan.org_id}/${plan.project_id} under your identity, within this budget.`
      : confirmKind === "stop"
        ? "Stop this plan? Its running workloads are cancelled now."
        : "Withdraw this plan? It never runs, and it no longer counts toward your open plans.";

  return (
    <>
      {proposed && (
        <p className="research-gate">
          Nothing runs until you approve.
          {!canApprove && " Only the person who proposed this plan can approve it."}
          {canApprove && !approve && " Review the full plan in Research before approving."}
        </p>
      )}
      {error && (
        <p className="dock-card-error" role="alert">
          {error}
        </p>
      )}
      {canApprove && proposed && approve && reviewable && (
        <label>
          <input
            type="checkbox"
            checked={reviewed}
            disabled={Boolean(pendingKind)}
            onChange={(event) => {
              setReviewedPlan(event.target.checked ? plan : null);
              if (confirmKind === "approve") setStatus("idle");
            }}
          />{" "}
          I reviewed these jobs, data access, payers, iteration authority and budget limits.
        </label>
      )}
      <div className="dock-card-actions">
        {status === "idle" && (
          <>
            {canApprove && approve && proposed && U.pb("Approve", () => ask("approve"), { dis: !reviewed })}
            {canApprove && proposed && U.btn("Withdraw", () => ask("withdraw"))}
            {canStop && ACTIVE_PLAN_STATES.has(plan.state) && U.btn("Stop", () => ask("stop"))}
          </>
        )}
        {confirmKind && (
          <>
            <span className="dock-card-confirm">{confirmText}</span>
            <button
              ref={confirmRef}
              className={`button ${ACTION_COPY[confirmKind][3]}`}
              type="button"
              onClick={() => void run(confirmKind)}
            >
              {ACTION_COPY[confirmKind][2]}
            </button>
            {U.btn("Cancel", () => setStatus("idle"))}
          </>
        )}
        {pendingKind && (
          <>
            <span role="status">{ACTION_COPY[pendingKind][0]}</span>
            {U.btn(ACTION_COPY[pendingKind][2], undefined, {
              v: pendingKind === "approve" ? "p" : "d",
              dis: true,
            })}
          </>
        )}
      </div>
    </>
  );
}

export interface ResearchPlanCardProps {
  plan: ResearchPlanSummary;
  canApprove: boolean;
  canStop: boolean;
  approve: (planId: string) => Promise<ResearchPlanSummary>;
  stop: (planId: string) => Promise<ResearchStopResult<ResearchPlanSummary>>;
  onUpdated?: (plan: ResearchStopResult<ResearchPlanSummary>) => void;
  refresh?: (planId: string, signal: AbortSignal) => Promise<ResearchPlanSummary>;
  saved?: boolean;
}

/** Monotonic, abort-safe plan reader with visibility-aware active polling. */
export function useLivePlan<T extends ResearchPlanSummary>(
  planId: string,
  load: ((id: string, signal: AbortSignal) => Promise<T>) | undefined,
  opts: { initial: T | null; fallbackErr?: string; revision?: number; onFresh?: (next: ResearchStopResult<T>) => void },
) {
  const [current, setCurrent] = useState<ResearchStopResult<T> | null>(opts.initial);
  const plan = current && "budget" in current ? current : null;
  const receipt = current && !("budget" in current) ? current : null;
  const [error, setError] = useState<Error | null>(null);
  const [reading, setReading] = useState(false);
  const planRef = useRef<ResearchStopResult<T> | null>(opts.initial);
  const gen = useRef(0);
  const inFlight = useRef<AbortController | null>(null);
  const onFreshRef = useRef(opts.onFresh);
  onFreshRef.current = opts.onFresh;
  const fallback = opts.fallbackErr ?? "Unable to load the research plan";

  const invalidate = useCallback(() => {
    gen.current += 1;
    inFlight.current?.abort();
    inFlight.current = null;
  }, []);
  const show = useCallback(
    (next: ResearchStopResult<T>, notify = false) => {
      const shown = planRef.current;
      if (shown?.id === next.id) {
        // A receipt replaces the document, even for an active "stopping" plan.
        // Neither a late poll nor a stale parent prop may restore its evidence.
        if (!("budget" in shown) || ("budget" in next && isOlderReading(next, shown))) return;
      }
      if (!("budget" in next)) {
        invalidate();
        setReading(false);
      }
      planRef.current = next;
      setCurrent(next);
      if (notify) onFreshRef.current?.(next);
    },
    [invalidate],
  );
  const reload = useCallback(() => {
    if (!load || (planRef.current?.id === planId && !("budget" in planRef.current))) return;
    inFlight.current?.abort();
    const ctrl = new AbortController();
    inFlight.current = ctrl;
    setReading(true);
    const ticket = ++gen.current;
    const stale = () => ctrl.signal.aborted || ticket !== gen.current;
    load(planId, ctrl.signal).then(
      (val) => {
        if (stale()) return;
        setReading(false);
        if (val.id !== planId) {
          setError(new Error("The returned research plan does not match the requested plan."));
          return;
        }
        if (!val.budget) {
          setError(new Error("The full research plan is unavailable."));
          return;
        }
        show(val, true);
        setError(null);
      },
      (err: unknown) => {
        if (stale()) return;
        setReading(false);
        setError(err instanceof Error ? err : new Error(fallback));
      },
    );
  }, [fallback, load, planId, show]);

  useEffect(() => {
    reload();
    return invalidate;
  }, [invalidate, opts.revision, reload]);
  const active = Boolean(load && plan && ACTIVE_PLAN_STATES.has(plan.state));
  useVisibilityPolling(reload, ACTIVE_PLAN_REFRESH_MS, active);
  return { plan, receipt, error, active, reading, show, invalidate, reload, setError };
}

export function ResearchPlanCard({
  plan,
  canApprove,
  canStop,
  stop,
  onUpdated,
  refresh,
  saved = false,
}: ResearchPlanCardProps) {
  const [known, setKnown] = useState(!saved);
  const live = useLivePlan(plan.id, refresh, {
    initial: plan,
    onFresh: (fresh) => {
      setKnown(true);
      onUpdated?.(fresh);
    },
  });
  useEffect(() => live.show(plan, false), [plan, live.show]);
  if (live.receipt) return <ResearchStopNotice receipt={live.receipt} dock />;
  const current = live.plan ?? plan;
  const unknown = !known && (live.error !== null || !refresh);
  const readAt = current.updated_at ?? current.created_at;
  const settled = !ACTIVE_PLAN_STATES.has(current.state) && current.state !== "proposed";

  return (
    <div
      className={`dock-card dock-card-plan dock-card-plan-${current.state}${settled ? " dock-card-plan-settled" : ""}`}
      data-testid="assistant-plan"
      role="group"
      aria-label={`Research plan ${current.title}`}
    >
      <div className="dock-card-title">
        <strong>
          <FlaskConical size={12} aria-hidden="true" /> {current.title}
        </strong>
        <ResearchStateBadge state={current.state} />
      </div>
      <span className="dock-card-meta">
        <span>Research plan</span>
        <span>{U.plural(current.jobs_planned, "job")}</span>
        <span className="monospace">
          {current.org_id}/{current.project_id}
        </span>
      </span>
      {unknown && (
        <p className="research-stale" role="status">
          Couldn't read this plan's current state; showing it as {planStateLabel(current.state)} at{" "}
          {readAt ? formatDateTime(readAt) : "an unknown time"}.{refresh && <> {U.tb("Retry", live.reload)}</>}
        </p>
      )}
      {U.kvList(
        [
          ["Budget", budgetSummary(current.budget), undefined, undefined, "plan-budget"],
          [
            "Iterates",
            current.iterate ? "yes - may plan further rounds within the budget" : "no - runs only these jobs",
          ],
          current.state !== "proposed" && [
            "Progress",
            `${current.spent.jobs_submitted} of ${current.budget.max_jobs} jobs, ${formatChipHours(current.spent.chip_hours)}, round ${current.current_round}`,
          ],
          current.stop_reason ? [stopReasonLabel(current.state), current.stop_reason] : null,
        ],
        "research-card-facts",
      )}
      <PlanActions
        plan={current}
        canApprove={canApprove}
        canStop={canStop}
        stop={stop}
        onActionStart={live.invalidate}
        onUpdated={(updated) => {
          live.show(updated, true);
          live.setError(null);
          setKnown(true);
        }}
      />
      <a className="text-button research-card-link" href={routeHash({ section: "research", planId: current.id })}>
        Open in Research
      </a>
    </div>
  );
}
