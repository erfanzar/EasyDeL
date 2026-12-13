// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { FlaskConical } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { errorMessage } from "../lib/errorDiagnostics";
import { formatChipHours, formatDateTime, formatDurationSeconds } from "../lib/format";
import { useVisibilityPolling } from "../lib/useVisibilityPolling";
import { routeHash } from "../routing";
import type { ResearchBudget, ResearchPlanState, ResearchPlanSummary } from "../types";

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

export function stopReasonLabel(state: string): string {
  if (state === "failed") return "Failed";
  if (state === "over_budget") return "Over budget";
  if (state === "stopping") return "Stopping";
  return "Stopped";
}

export function isOlderReading(next: ResearchPlanSummary, shown: ResearchPlanSummary): boolean {
  if (next.id !== shown.id) return false;
  const a = next.updated_at ? Date.parse(next.updated_at) : Number.NaN;
  const b = shown.updated_at ? Date.parse(shown.updated_at) : Number.NaN;
  return Number.isFinite(a) && Number.isFinite(b) && a < b;
}

export function ResearchStateBadge({ state }: { state: string }) {
  const tone = STATE_META[state as ResearchPlanState]?.tone ?? "unknown";
  return (
    <span className={`status-badge status-${tone}`} data-testid="research-state">
      <span className="status-dot" aria-hidden="true" />
      {planStateLabel(state)}
    </span>
  );
}

export const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;

export function budgetSummary(budget: ResearchBudget): string {
  return [
    plural(budget.max_jobs, "job"),
    formatChipHours(budget.max_chip_hours),
    formatDurationSeconds(budget.max_wall_seconds),
    budget.max_rounds == null
      ? `up to ${DEFAULT_MAX_RESEARCH_ROUNDS} rounds (default)`
      : plural(budget.max_rounds, "round"),
  ].join(" · ");
}

type ActionKind = "approve" | "stop" | "withdraw";
type ActionStatus = "idle" | `confirm-${ActionKind}` | `pending-${ActionKind}`;

const ACTION_COPY: Record<ActionKind, { pending: string; failure: string; confirmLabel: string; tone: string }> = {
  approve: {
    pending: "Approving…",
    failure: "The plan was not approved",
    confirmLabel: "Confirm approve",
    tone: "button-primary",
  },
  stop: {
    pending: "Stopping…",
    failure: "The plan was not stopped",
    confirmLabel: "Confirm stop",
    tone: "button-danger",
  },
  withdraw: {
    pending: "Withdrawing…",
    failure: "The plan was not withdrawn",
    confirmLabel: "Confirm withdraw",
    tone: "button-danger",
  },
};

export interface PlanActionsProps<T extends ResearchPlanSummary> {
  plan: T;
  canApprove: boolean;
  canStop: boolean;
  approve: (planId: string) => Promise<T>;
  stop: (planId: string) => Promise<T>;
  onUpdated: (plan: T) => void;
  stateKnown?: boolean;
  onActionStart?: () => void;
}

export function PlanActions<T extends ResearchPlanSummary>({
  plan,
  canApprove,
  canStop,
  approve,
  stop,
  onUpdated,
  stateKnown = true,
  onActionStart,
}: PlanActionsProps<T>) {
  const [status, setStatus] = useState<ActionStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  const proposed = plan.state === "proposed";

  useEffect(() => {
    if (status.startsWith("confirm-")) confirmRef.current?.focus();
  }, [status]);

  const ask = (kind: ActionKind) => {
    setError(null);
    setStatus(`confirm-${kind}`);
  };

  const run = async (kind: ActionKind) => {
    setStatus(`pending-${kind}`);
    setError(null);
    onActionStart?.();
    try {
      onUpdated(await (kind === "approve" ? approve(plan.id) : stop(plan.id)));
      setStatus("idle");
    } catch (failure) {
      setStatus("idle");
      setError(errorMessage(failure, ACTION_COPY[kind].failure));
    }
  };

  const confirmKind = status.startsWith("confirm-") ? (status.slice(8) as ActionKind) : null;
  const pendingKind = status.startsWith("pending-") ? (status.slice(8) as ActionKind) : null;
  const confirmText =
    confirmKind === "approve"
      ? `Approve and start it? The plane submits up to ${plural(plan.budget.max_jobs, "job")} in ${plan.org_id}/${plan.project_id} under your identity, within this budget.`
      : confirmKind === "stop"
        ? "Stop this plan? Its running workloads are cancelled now."
        : "Withdraw this plan? It never runs, and it no longer counts toward your open plans.";

  return (
    <>
      {proposed && (
        <p className="research-gate">
          Nothing runs until you approve.
          {!canApprove && " Only the person who proposed this plan can approve it."}
          {canApprove && !stateKnown && " Approve appears once the plane confirms it is still proposed."}
        </p>
      )}
      {error && (
        <p className="dock-card-error" role="alert">
          {error}
        </p>
      )}
      <div className="dock-card-actions">
        {status === "idle" && (
          <>
            {canApprove && stateKnown && proposed && (
              <button className="button button-primary" type="button" onClick={() => ask("approve")}>
                Approve
              </button>
            )}
            {canApprove && proposed && (
              <button className="button button-secondary" type="button" onClick={() => ask("withdraw")}>
                Withdraw
              </button>
            )}
            {canStop && ACTIVE_PLAN_STATES.has(plan.state) && (
              <button className="button button-secondary" type="button" onClick={() => ask("stop")}>
                Stop
              </button>
            )}
          </>
        )}
        {confirmKind && (
          <>
            <span className="dock-card-confirm">{confirmText}</span>
            <button
              ref={confirmRef}
              className={`button ${ACTION_COPY[confirmKind].tone}`}
              type="button"
              onClick={() => void run(confirmKind)}
            >
              {ACTION_COPY[confirmKind].confirmLabel}
            </button>
            <button className="button button-secondary" type="button" onClick={() => setStatus("idle")}>
              Cancel
            </button>
          </>
        )}
        {pendingKind && (
          <>
            <span role="status">{ACTION_COPY[pendingKind].pending}</span>
            <button className={`button ${ACTION_COPY[pendingKind].tone}`} type="button" disabled>
              {ACTION_COPY[pendingKind].confirmLabel}
            </button>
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
  stop: (planId: string) => Promise<ResearchPlanSummary>;
  onUpdated?: (plan: ResearchPlanSummary) => void;
  refresh?: (planId: string, signal: AbortSignal) => Promise<ResearchPlanSummary>;
  saved?: boolean;
}

export function ResearchPlanCard({
  plan,
  canApprove,
  canStop,
  approve,
  stop,
  onUpdated,
  refresh,
  saved = false,
}: ResearchPlanCardProps) {
  const [current, setCurrent] = useState(plan);
  const currentRef = useRef(plan);
  const [known, setKnown] = useState(!saved);
  const [readFailed, setReadFailed] = useState(false);
  const generation = useRef(0);
  const inFlight = useRef<AbortController | null>(null);
  const onUpdatedRef = useRef(onUpdated);
  onUpdatedRef.current = onUpdated;

  const show = useCallback((next: ResearchPlanSummary, notify: boolean) => {
    if (isOlderReading(next, currentRef.current)) return;
    currentRef.current = next;
    setCurrent(next);
    if (notify) onUpdatedRef.current?.(next);
  }, []);
  useEffect(() => show(plan, false), [plan, show]);

  const invalidate = useCallback(() => {
    generation.current += 1;
    inFlight.current?.abort();
    inFlight.current = null;
  }, []);

  const read = useCallback(() => {
    if (!refresh) return;
    inFlight.current?.abort();
    const controller = new AbortController();
    inFlight.current = controller;
    const ticket = ++generation.current;
    const stale = () => controller.signal.aborted || ticket !== generation.current;
    refresh(plan.id, controller.signal).then(
      (fresh) => {
        if (stale()) return;
        show(fresh, true);
        setKnown(true);
        setReadFailed(false);
      },
      () => !stale() && setReadFailed(true),
    );
  }, [plan.id, refresh, show]);

  useEffect(() => {
    read();
    return invalidate;
  }, [read, invalidate]);
  useVisibilityPolling(read, ACTIVE_PLAN_REFRESH_MS, Boolean(refresh) && ACTIVE_PLAN_STATES.has(current.state));

  const unknown = !known && (readFailed || !refresh);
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
        research plan · {plural(current.jobs_planned, "job")} · {current.org_id}/{current.project_id}
      </span>
      {unknown && (
        <p className="research-stale" role="status">
          Couldn't read this plan's current state; showing it as {planStateLabel(current.state)} at{" "}
          {readAt ? formatDateTime(readAt) : "an unknown time"}.
          {refresh && (
            <>
              {" "}
              <button className="text-button" type="button" onClick={read}>
                Retry
              </button>
            </>
          )}
        </p>
      )}
      <dl className="research-card-facts">
        <div>
          <dt>Budget</dt>
          <dd data-testid="plan-budget">{budgetSummary(current.budget)}</dd>
        </div>
        <div>
          <dt>Iterates</dt>
          <dd>{current.iterate ? "yes — may plan further rounds within the budget" : "no — runs only these jobs"}</dd>
        </div>
        {current.state !== "proposed" && (
          <div>
            <dt>Progress</dt>
            <dd>
              {current.spent.jobs_submitted} / {current.budget.max_jobs} jobs ·{" "}
              {formatChipHours(current.spent.chip_hours)} · round {current.current_round}
            </dd>
          </div>
        )}
        {current.stop_reason && (
          <div>
            <dt>{stopReasonLabel(current.state)}</dt>
            <dd>{current.stop_reason}</dd>
          </div>
        )}
      </dl>
      <PlanActions
        plan={current}
        canApprove={canApprove}
        canStop={canStop}
        approve={approve}
        stop={stop}
        stateKnown={known}
        onActionStart={invalidate}
        onUpdated={(updated) => {
          show(updated, true);
          setKnown(true);
          setReadFailed(false);
        }}
      />
      <a className="text-button research-card-link" href={routeHash({ section: "research", planId: current.id })}>
        Open in Research
      </a>
    </div>
  );
}
