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
import type { ResearchBudget, ResearchPlanState, ResearchPlanSummary } from "../types";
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

export const budgetSummary = (budget: ResearchBudget): string =>
  [
    U.plural(budget.max_jobs, "job"),
    formatChipHours(budget.max_chip_hours),
    formatDurationSeconds(budget.max_wall_seconds),
    budget.max_rounds == null
      ? `up to ${DEFAULT_MAX_RESEARCH_ROUNDS} rounds (default)`
      : U.plural(budget.max_rounds, "round"),
  ].join(" · ");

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
            {canApprove && stateKnown && proposed && U.pb("Approve", () => ask("approve"))}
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
  stop: (planId: string) => Promise<ResearchPlanSummary>;
  onUpdated?: (plan: ResearchPlanSummary) => void;
  refresh?: (planId: string, signal: AbortSignal) => Promise<ResearchPlanSummary>;
  saved?: boolean;
}

/** Monotonic, abort-safe plan reader with visibility-aware active polling. */
export function useLivePlan<T extends ResearchPlanSummary>(
  planId: string,
  load: ((id: string, signal: AbortSignal) => Promise<T>) | undefined,
  opts: { initial: T | null; fallbackErr?: string; revision?: number; onFresh?: (next: T) => void },
) {
  const [plan, setPlan] = useState<T | null>(opts.initial);
  const [error, setError] = useState<Error | null>(null);
  const planRef = useRef<T | null>(opts.initial);
  const gen = useRef(0);
  const inFlight = useRef<AbortController | null>(null);
  const onFreshRef = useRef(opts.onFresh);
  onFreshRef.current = opts.onFresh;
  const fallback = opts.fallbackErr ?? "Unable to load the research plan";

  const show = useCallback((next: T, notify = false) => {
    if (planRef.current && isOlderReading(next, planRef.current)) return;
    planRef.current = next;
    setPlan(next);
    if (notify) onFreshRef.current?.(next);
  }, []);
  const invalidate = useCallback(() => {
    gen.current += 1;
    inFlight.current?.abort();
    inFlight.current = null;
  }, []);
  const reload = useCallback(() => {
    if (!load) return;
    inFlight.current?.abort();
    const ctrl = new AbortController();
    inFlight.current = ctrl;
    const ticket = ++gen.current;
    const stale = () => ctrl.signal.aborted || ticket !== gen.current;
    load(planId, ctrl.signal).then(
      (val) => {
        if (stale()) return;
        show(val, true);
        setError(null);
      },
      (err: unknown) => {
        if (!stale()) setError(err instanceof Error ? err : new Error(fallback));
      },
    );
  }, [fallback, load, planId, show]);

  useEffect(() => {
    reload();
    return invalidate;
  }, [invalidate, opts.revision, reload]);
  const active = Boolean(load && plan && ACTIVE_PLAN_STATES.has(plan.state));
  useVisibilityPolling(reload, ACTIVE_PLAN_REFRESH_MS, active);
  return { plan, error, active, show, invalidate, reload, setError };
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
  const [known, setKnown] = useState(!saved);
  const live = useLivePlan(plan.id, refresh, {
    initial: plan,
    onFresh: (fresh) => {
      setKnown(true);
      onUpdated?.(fresh);
    },
  });
  useEffect(() => live.show(plan, false), [plan, live.show]);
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
        research plan · {U.plural(current.jobs_planned, "job")} · {current.org_id}/{current.project_id}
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
            current.iterate ? "yes — may plan further rounds within the budget" : "no — runs only these jobs",
          ],
          current.state !== "proposed" && [
            "Progress",
            `${current.spent.jobs_submitted} / ${current.budget.max_jobs} jobs · ${formatChipHours(current.spent.chip_hours)} · round ${current.current_round}`,
          ],
          current.stop_reason ? [stopReasonLabel(current.state), current.stop_reason] : null,
        ],
        "research-card-facts",
      )}
      <PlanActions
        plan={current}
        canApprove={canApprove}
        canStop={canStop}
        approve={approve}
        stop={stop}
        stateKnown={known}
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
