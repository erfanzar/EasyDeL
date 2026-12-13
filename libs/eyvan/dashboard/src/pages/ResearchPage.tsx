// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ArrowLeft, ChevronDown, ChevronRight } from "lucide-react";
import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ErrorState, LoadingState } from "../components/PageState";
import { ProgressBar } from "../components/ProgressBar";
import {
  ACTIVE_PLAN_REFRESH_MS,
  ACTIVE_PLAN_STATES,
  PlanActions,
  ResearchStateBadge,
  budgetSummary,
  isOlderReading,
  plural,
  stopReasonLabel,
} from "../components/ResearchPlanCard";
import { Panel, type DataColumn } from "../components/ui";
import {
  formatChipHours,
  formatChipHoursAgainst,
  formatDateTime,
  formatDurationSeconds,
  knownPercent,
} from "../lib/format";
import { useVisibilityPolling } from "../lib/useVisibilityPolling";
import type * as T from "../types";
import * as U from "../components/ui";

export { ACTIVE_PLAN_REFRESH_MS };

export interface ResearchActions {
  approve: (planId: string) => Promise<T.ResearchPlan>;
  stop: (planId: string) => Promise<T.ResearchPlan>;
  currentSubject?: string;
  canAdminister: boolean;
}

const jobTone = (s: string) =>
  s === "succeeded"
    ? "completed"
    : s === "not_submitted"
      ? "planning"
      : /^(running|checkpointing)$/.test(s)
        ? "running"
        : /^(failed|refused)$/.test(s)
          ? "failed"
          : /^cancel/.test(s)
            ? "cancelled"
            : /^(pending|admitted|leased|dispatching)$/.test(s)
              ? "queued"
              : "unknown";
const when = (v: string | null | undefined) => (v ? formatDateTime(v) : "—");
const elapsedSec = (p: T.ResearchPlan) =>
  p.started_at
    ? Math.max(
        0,
        ((p.finished_at ? new Date(p.finished_at).getTime() : Date.now()) - new Date(p.started_at).getTime()) / 1000,
      )
    : 0;

function keyedNotes(notes: T.ResearchPlanNote[]) {
  const seen = new Map<string, number>();
  return notes
    .map((note) => {
      const base = `${note.t ?? ""}|${note.kind}|${note.text}`,
        n = seen.get(base) ?? 0;
      seen.set(base, n + 1);
      return { key: n ? `${base}|${n}` : base, note };
    })
    .reverse();
}

export function ResearchPage({
  loadPlans,
  onOpenPlan,
  refreshRevision = 0,
}: {
  loadPlans: (s: AbortSignal) => Promise<T.ResearchPlanSummary[]>;
  onOpenPlan: (id: string) => void;
  refreshRevision?: number;
}) {
  const [st, patch] = U.usePatch({ state: "all", q: "", active: false });

  const res = U.useQuery(
    async (s) => {
      const list = await loadPlans(s);
      if (!s.aborted) patch({ active: list.some((p) => ACTIVE_PLAN_STATES.has(p.state)) });
      return list;
    },
    [loadPlans],
    { rev: refreshRevision, pollMs: st.active ? ACTIVE_PLAN_REFRESH_MS : 0 },
  );
  const plans = res.data;
  const ordered = useMemo(() => (plans ? [...plans].reverse() : []), [plans]);
  const stateOpts = useMemo(() => [...new Set(ordered.map((p) => p.state))], [ordered]);
  const filtered = useMemo(() => {
    const q = st.q.trim().toLowerCase();
    return ordered.filter(
      (p) =>
        (st.state === "all" || p.state === st.state) &&
        (!q || `${p.title} ${p.id} ${p.subject} ${p.org_id}/${p.project_id}`.toLowerCase().includes(q)),
    );
  }, [ordered, st.q, st.state]);

  const columns = useMemo<DataColumn<T.ResearchPlanSummary>[]>(
    () => [
      U.col("state", "State", (p) => <ResearchStateBadge state={p.state} />),
      U.col("plan", "Plan", (p) => (
        <>
          {U.tb(p.title, () => onOpenPlan(p.id), "run-name")}
          <small className="run-id">
            {p.id} · {p.org_id}/{p.project_id}
            {p.iterate ? " · iterates" : ""}
          </small>
        </>
      )),
      U.col("owner", "Owner", (p) => p.subject),
      U.col("jobs", "Jobs", (p) => `${p.spent.jobs_submitted} / ${p.budget.max_jobs}`, "H:numeric"),
      U.col(
        "ch",
        "Chip-hours",
        (p) => formatChipHoursAgainst(p.spent.chip_hours, p.budget.max_chip_hours).join(" / "),
        "H:numeric",
      ),
      U.col("round", "Round", (p) => p.current_round, "H:numeric"),
      U.col("upd", "Updated", (p) => when(p.updated_at), "nowrap"),
    ],
    [onOpenPlan],
  );

  if (res.error && !plans) return <ErrorState message={res.error.message} onRetry={res.reload} />;
  if (!plans) return <LoadingState label="Loading research plans" />;

  return (
    <div className="page-stack">
      <div className="tracking-meta">
        <span>Research</span>
        <span>{plural(plans.length, "plan")}</span>
        <span>{st.active ? `Refresh · ${ACTIVE_PLAN_REFRESH_MS / 1000}s while active` : "Refresh · on change"}</span>
      </div>
      {res.error &&
        U.refreshWarn(`Refresh failed; showing the last reading. ${res.error.message}`, res.error, res.reload, {
          role: "alert",
        })}
      <Panel
        title="Research plans"
        subtitle="Budgeted sets of jobs the assistant proposed. Nothing runs until the owner approves; the plane then submits and iterates them as that owner, within the budget."
        className="data-panel"
      >
        {ordered.length > 0 &&
          U.filterBar(
            st.q,
            (q) => patch({ q }),
            "Filter research plans",
            "Filter plan title, ID, owner, or project…",
            filtered.length,
            ordered.length,
            stateOpts.length > 1 &&
              U.fsel("Filter by plan state", st.state, (state) => patch({ state }), [
                ["all", "All states"],
                ...stateOpts.map((s) => [s, s.replace(/_/g, " ")] as const),
              ]),
          )}
        {U.tbl(filtered, columns, (p) => p.id, {
          cls: "research-table",
          empty: ordered.length
            ? ["No matching plans", "Clear the search or state filter to see all research plans."]
            : [
                "No research plans yet",
                "Ask the assistant to plan a sweep or an experiment; it proposes a budgeted plan for you to approve.",
              ],
        })}
      </Panel>
    </div>
  );
}

export function ResearchPlanPage(
  p: ResearchActions & {
    planId: string;
    loadPlan: (id: string, s: AbortSignal) => Promise<T.ResearchPlan>;
    onBack: () => void;
    onOpenWorkload: (id: string) => void;
    refreshRevision?: number;
  },
) {
  const { planId, loadPlan, refreshRevision = 0 } = p;
  const [plan, setPlan] = useState<T.ResearchPlan | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [rev, setRev] = useState(0);
  const [expandedJobs, setExpandedJobs] = useState<Set<number>>(() => new Set());
  const planRef = useRef<T.ResearchPlan | null>(null),
    gen = useRef(0),
    inFlight = useRef<AbortController | null>(null);
  const active = plan !== null && ACTIVE_PLAN_STATES.has(plan.state);

  useVisibilityPolling(() => setRev((v) => v + 1), ACTIVE_PLAN_REFRESH_MS, active);
  const show = useCallback((next: T.ResearchPlan) => {
    if (planRef.current && isOlderReading(next, planRef.current)) return;
    planRef.current = next;
    setPlan(next);
  }, []);

  useEffect(() => {
    const controller = new AbortController(),
      ticket = ++gen.current;
    inFlight.current = controller;
    const stale = () => controller.signal.aborted || ticket !== gen.current;
    loadPlan(planId, controller.signal)
      .then((val) => {
        if (!stale()) {
          show(val);
          setError(null);
        }
      })
      .catch((r: unknown) => {
        if (!stale()) setError(r instanceof Error ? r : new Error("Unable to load the research plan"));
      });
    return () => controller.abort();
  }, [loadPlan, planId, refreshRevision, rev, show]);

  const invalidate = useCallback(() => {
    gen.current += 1;
    inFlight.current?.abort();
    inFlight.current = null;
  }, []);
  const updated = useCallback(
    (next: T.ResearchPlan) => {
      show(next);
      setError(null);
    },
    [show],
  );
  const notes = useMemo(() => (plan ? keyedNotes(plan.notes) : []), [plan?.notes]);

  if (error && !plan) return <ErrorState message={error.message} onRetry={() => setRev((v) => v + 1)} />;
  if (!plan) return <LoadingState label="Loading research plan" />;

  const owner = p.currentSubject === undefined || plan.subject === p.currentSubject,
    elapsed = elapsedSec(plan);
  const meters: Array<[string, number, number, string]> = [
    [
      "Jobs",
      plan.spent.jobs_submitted,
      plan.budget.max_jobs,
      `${plan.spent.jobs_submitted} of ${plan.budget.max_jobs} submitted`,
    ],
    [
      "Chip-hours",
      plan.spent.chip_hours,
      plan.budget.max_chip_hours,
      `${formatChipHoursAgainst(plan.spent.chip_hours, plan.budget.max_chip_hours)[0]} of ${formatChipHours(plan.budget.max_chip_hours)}`,
    ],
    [
      "Wall time",
      elapsed,
      plan.budget.max_wall_seconds,
      `${plan.started_at ? formatDurationSeconds(elapsed) : "not started"} of ${formatDurationSeconds(plan.budget.max_wall_seconds)}`,
    ],
    ...(plan.budget.max_rounds != null
      ? ([
          ["Rounds", plan.spent.rounds, plan.budget.max_rounds, `${plan.spent.rounds} of ${plan.budget.max_rounds}`],
        ] as Array<[string, number, number, string]>)
      : []),
  ];
  const metaRows: Array<[string, string | number, string?]> = [
    ["Iterates", plan.iterate ? "yes" : "no"],
    ["Round", plan.current_round],
    [
      "Approved",
      plan.approved_at ? `${when(plan.approved_at)}${plan.approved_by ? ` by ${plan.approved_by}` : ""}` : "—",
    ],
    ["Started", when(plan.started_at)],
    ["Finished", when(plan.finished_at)],
    ...(plan.stop_reason
      ? [
          [
            stopReasonLabel(plan.state),
            plan.stop_reason,
            plan.state === "failed" ? "text-critical" : plan.state === "over_budget" ? "text-warning" : undefined,
          ] as [string, string, string?],
        ]
      : []),
  ];

  return (
    <div className="page-stack">
      <div className="tracking-meta">
        <span className="tracking-meta-literal">Research plan · {plan.id}</span>
        <span className="tracking-meta-literal">
          {plan.org_id} / {plan.project_id}
        </span>
        <span className="tracking-meta-literal">Owner · {plan.subject}</span>
        {active && <span>Refresh · {ACTIVE_PLAN_REFRESH_MS / 1000}s</span>}
      </div>
      {error &&
        U.refreshWarn(`Refresh failed; showing the last reading. ${error.message}`, error, () => setRev((v) => v + 1), {
          role: "alert",
        })}

      <section className="run-heading research-heading">
        <div>
          {U.tb("All plans", p.onBack, undefined, { icon: ArrowLeft })}
          <h2>
            {plan.title} <ResearchStateBadge state={plan.state} />
          </h2>
          {plan.goal && <p className="research-goal">{plan.goal}</p>}
          <p className="research-budget-line">Budget · {budgetSummary(plan.budget)}</p>
          <div className="research-actions">
            <PlanActions
              plan={plan}
              canApprove={owner}
              canStop={owner || p.canAdminister}
              approve={p.approve}
              stop={p.stop}
              onUpdated={updated}
              onActionStart={invalidate}
            />
          </div>
        </div>
        <div className="run-heading-meta">
          {metaRows.map(([k, v, c]) => (
            <span key={k}>
              {k} <strong className={c}>{v}</strong>
            </span>
          ))}
        </div>
      </section>

      {U.region(
        {
          aria: "Spend against budget",
          title: "Spend against budget",
          sub: "The plane's own conservative accounting; it stops the plan when a limit is reached.",
        },
        <div className="research-meters">
          {meters.map(([label, used, limit, detail]) => {
            const value = knownPercent(used, limit);
            const tone =
              value !== null && limit > 0 && used >= limit ? "red" : value !== null && value >= 80 ? "amber" : "accent";
            return (
              <div key={label} className="research-meter">
                <div className="research-meter-head">
                  <span>{label}</span>
                  <span className="numeric">{detail}</span>
                </div>
                <ProgressBar value={value} label={`${label} used`} tone={tone} />
              </div>
            );
          })}
        </div>,
      )}

      {U.region(
        {
          aria: "Jobs",
          cls: "data-panel",
          title: "Jobs",
          sub: `${plan.jobs.length} planned · ${plan.workload_ids.length} submitted · ${plan.remaining.jobs} more allowed`,
        },
        <div className="table-scroll">
          <table className="data-table research-jobs-table">
            <thead>
              <tr>
                <th className="numeric">#</th>
                <th>Job</th>
                <th className="numeric">Round</th>
                <th>State</th>
                <th>Workload</th>
                <th>Submitted</th>
              </tr>
            </thead>
            <tbody>
              {plan.jobs.map((job) => {
                const hasSpec = job.spec && Object.keys(job.spec).length > 0,
                  open = expandedJobs.has(job.index);
                return (
                  <Fragment key={job.index}>
                    <tr data-testid="research-job">
                      <td className="numeric">{job.index}</td>
                      <td>
                        <div className="research-job-cell">
                          <strong>{job.name}</strong>
                          {hasSpec &&
                            U.tb(
                              open ? "Hide spec" : "Inspect spec",
                              () => setExpandedJobs((s) => U.toggleSet(s, job.index)),
                              undefined,
                              {
                                expanded: open,
                                icon: open ? ChevronDown : ChevronRight,
                              },
                            )}
                        </div>
                        {(job.error || job.failure_reason) && (
                          <small className="research-job-error">{job.error ?? job.failure_reason}</small>
                        )}
                      </td>
                      <td className="numeric">{job.round}</td>
                      <td>{U.statusPill(jobTone(job.state), job.state.replace(/_/g, " "))}</td>
                      <td>{job.workload_id ? U.tb(job.workload_id, () => p.onOpenWorkload(job.workload_id!)) : "—"}</td>
                      <td className="nowrap">{when(job.submitted_at)}</td>
                    </tr>
                    {hasSpec && open && (
                      <tr className="research-job-spec-row">
                        <td colSpan={6}>
                          <pre className="research-job-spec-pre">{JSON.stringify(job.spec, null, 2)}</pre>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>,
      )}

      {U.region(
        { aria: "Notes", title: "Notes", sub: "What the plane and the iteration model did, and why." },
        notes.length ? (
          <ol className="research-notes">
            {notes.map(({ key, note }) => (
              <li key={key}>
                <span className="research-note-time">{when(note.t)}</span>
                <span className="research-note-kind">{note.kind}</span>
                <span>{note.text}</span>
              </li>
            ))}
          </ol>
        ) : (
          U.empty("No notes yet", "The plane records each step it takes for this plan here.")
        ),
      )}
    </div>
  );
}
