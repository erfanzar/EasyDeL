// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { ArrowLeft, FlaskConical, Sparkles } from "lucide-react";
import { useCallback, useMemo, useRef } from "react";
import {
  ACTIVE_PLAN_REFRESH_MS,
  ACTIVE_PLAN_STATES,
  PlanActions,
  ResearchStateBadge,
  ResearchStopNotice,
  budgetLimits,
  stopReasonLabel,
  useLivePlan,
} from "../components/ResearchPlanCard";
import { ResearchPlanReview } from "../components/ResearchPlanReview";
import { MetaItem } from "../components/TrackingMeta";
import * as U from "../components/ui";
import { formatDateTime } from "../lib/format";
import { usePolledResource } from "../lib/usePolledResource";
import { isEvidenceId } from "../routing";
import type * as T from "../types";
import { ResearchBudgetCell, ResearchBudgetMeters } from "./researchBudget";
import "../styles/analysis.css";

export { ACTIVE_PLAN_REFRESH_MS };

export interface ResearchActions {
  approve: (planId: string) => Promise<T.ResearchPlan>;
  stop: (planId: string) => Promise<T.ResearchStopResult>;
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
const when = (v: string | null | undefined) => (v ? formatDateTime(v) : "-");
const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const recordedScore = (job: T.ResearchPlanJob) =>
  job.workload_id && job.score?.job_index === job.index && finite(job.score.value) ? job.score : null;
const objectiveMetrics = {
  loss: "loss",
  accuracy: "accuracy",
  eval_loss: "evaluation loss",
  eval_accuracy: "evaluation accuracy",
} as const;
const objectiveStops = new Map([
  ["target_reached", "Target reached"],
  ["plateau", "Objective plateaued"],
  ["no_score", "No score recorded for the round"],
]);

const trialState = (state: string) => {
  switch (state) {
    case "not_submitted":
      return "Proposed, not submitted";
    case "pending":
      return "Queued";
    case "succeeded":
      return "Completed";
    case "refused":
      return "Submission refused";
    case "unknown":
      return "Workload state unknown";
    default:
      return state.charAt(0).toUpperCase() + state.slice(1).replace(/_/g, " ");
  }
};

const field = (record: unknown, key: string): unknown =>
  record !== null && typeof record === "object" ? Object.getOwnPropertyDescriptor(record, key)?.value : undefined;
const datasetLabel = (value: unknown) =>
  typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9_.+-]{0,95}$/.test(value) ? value : null;

function trialDataset(spec: T.ResearchPlanJob["spec"]) {
  const dataset = field(field(spec, "backend_options"), "research_dataset");
  const variant = datasetLabel(field(dataset, "variant"));
  const revision = datasetLabel(field(dataset, "revision"));
  const split = datasetLabel(field(dataset, "split"));
  if (!variant || !revision || /^(latest|main|head|master)$/i.test(revision)) return "Not recorded";
  return [variant, revision, split].filter(Boolean).join(", ");
}

// Match the runner's allowlist. Do not display arbitrary spec fields, env vars or backend options.
const tunables = [
  ["learning_rate", "Learning rate", (n: number) => n > 0 && n <= 1],
  ["weight_decay", "Weight decay", (n: number) => n >= 0 && n <= 1],
  ["dropout", "Dropout", (n: number) => n >= 0 && n < 1],
  ["seed", "Seed", (n: number) => Number.isInteger(n) && n >= 0 && n < 2 ** 32],
] as const;

function TrialDeltas({ job, baseline }: { job: T.ResearchPlanJob; baseline: T.ResearchPlanJob | undefined }) {
  if (!baseline) return "Trial 0 not recorded";
  if (job.index === baseline.index) return "Baseline (trial 0)";
  const params = field(field(job.spec, "backend_options"), "hyperparameters");
  const baseParams = field(field(baseline.spec, "backend_options"), "hyperparameters");
  const deltas = tunables.flatMap(([key, label, valid]) => {
    const previous = field(baseParams, key),
      current = field(params, key);
    const from = finite(previous) && valid(previous) ? previous : null;
    const to = finite(current) && valid(current) ? current : null;
    return from === to
      ? []
      : [
          <small key={key} className="run-id">
            {label}: {from ?? "not recorded"} → {to ?? "not recorded"}
          </small>,
        ];
  });
  return deltas.length ? <>{deltas}</> : "No recorded changes";
}

function TrialScore({ job, score }: { job: T.ResearchPlanJob; score: T.ResearchScore | null }) {
  const finalLoss = job.loss?.final;
  return (
    <>
      {score ? (
        <>
          <strong>{score.value}</strong>
          <small className="run-id">
            {score.source === "progress_report" ? "Progress report" : "Training log"}, attempt {score.attempt}
            {score.step != null && `, step ${score.step}`}
            {score.rank != null && `, rank ${score.rank}`}
          </small>
        </>
      ) : (
        "No score recorded"
      )}
      {finite(finalLoss) && score?.source !== "training_log" && (
        <small className="run-id">Recorded final loss: {finalLoss}</small>
      )}
    </>
  );
}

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
  onPlanWithAssistant,
  assistantConfigured,
  onSetUpProvider,
  refreshRevision = 0,
}: {
  loadPlans: (s: AbortSignal) => Promise<T.ResearchPlanSummary[]>;
  onOpenPlan: (id: string) => void;
  onPlanWithAssistant?: () => void;
  /** False when no assistant provider exists. Leave undefined while that is unknown. */
  assistantConfigured?: boolean;
  /** Opens provider settings. Pass it only to people who may add a provider. */
  onSetUpProvider?: () => void;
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
  const stateOpts = useMemo(() => {
    const states = new Set(ordered.map((p) => p.state));
    if (st.state !== "all") states.add(st.state as T.ResearchPlanState);
    return [...states];
  }, [ordered, st.state]);
  const filtered = useMemo(() => {
    const q = st.q.trim().toLowerCase();
    return ordered.filter(
      (p) =>
        (st.state === "all" || p.state === st.state) &&
        (!q || `${p.title} ${p.id} ${p.subject} ${p.org_id}/${p.project_id}`.toLowerCase().includes(q)),
    );
  }, [ordered, st.q, st.state]);

  const columns = useMemo<U.DataColumn<T.ResearchPlanSummary>[]>(
    () => [
      U.col("plan", "Plan", (p) => (
        <>
          <button
            type="button"
            className="run-name"
            onClick={(event) => {
              event.stopPropagation();
              onOpenPlan(p.id);
            }}
          >
            {p.title}
          </button>
          <small className="run-id">
            <span className="monospace">{p.id}</span>
            <span>
              {p.org_id}/{p.project_id}
            </span>
            {p.iterate && <span>Iterates</span>}
          </small>
        </>
      )),
      U.col("state", "State", (p) => <ResearchStateBadge state={p.state} />),
      U.col("owner", "Owner", (p) => p.subject),
      U.col("jobs", "Jobs", (p) => `${p.spent.jobs_submitted} / ${p.budget.max_jobs}`, "H:numeric"),
      U.col("ch", "Chip-hours", (p) => <ResearchBudgetCell plan={p} kind="chip-hours" />),
      U.col("cost", "Cost (USD)", (p) => <ResearchBudgetCell plan={p} kind="cost" />),
      ...(ordered.some((p) => p.iterate || p.current_round > 0)
        ? [U.col<T.ResearchPlanSummary>("round", "Round", (p) => p.current_round, "H:numeric")]
        : []),
      U.col("upd", "Updated", (p) => when(p.updated_at), "nowrap"),
    ],
    [onOpenPlan, ordered],
  );

  if (res.error && !plans) return <U.ErrorState message={res.error.message} onRetry={res.reload} />;
  if (!plans) return <U.LoadingState label="Loading research plans" />;
  const needsProvider = assistantConfigured === false;

  return (
    <div className="page-stack research-index">
      <U.PageHeading
        title="Research plans"
        description="Review proposed experiments and track jobs against each plan’s budget."
        actions={
          !needsProvider && onPlanWithAssistant && U.pb("Plan with assistant", onPlanWithAssistant, { icon: Sparkles })
        }
      />
      {needsProvider && (
        <U.Panel className="research-setup" ariaLabel="Assistant provider">
          <div>
            <h2>Research plans need an assistant provider</h2>
            <p>
              Once a model provider is connected, the assistant can plan a sweep or an experiment for you to approve.
              {!onSetUpProvider && " Ask a fleet admin to add one."}
            </p>
          </div>
          {onSetUpProvider && U.pb("Set up a provider", onSetUpProvider)}
        </U.Panel>
      )}
      {res.error &&
        U.refreshWarn(`Refresh failed; showing the last reading. ${res.error.message}`, res.error, res.reload, {
          role: "alert",
        })}
      {(ordered.length > 0 || !needsProvider) && (
        <U.Panel className="data-panel">
          {ordered.length > 0 && (
            <U.FilterBar>
              <div className="filter-group">
                {U.searchBox(st.q, (q) => patch({ q }), "Filter research plans", "Search plans, owners or projects…")}
                {(stateOpts.length > 1 || st.state !== "all") &&
                  U.srSel("Filter by plan state", st.state, (state) => patch({ state }), [
                    ["all", "All states"],
                    ...stateOpts.map((s): [string, string] => [s, s.replace(/_/g, " ")]),
                  ])}
                {(st.q || st.state !== "all") &&
                  U.btn("Clear filters", () => patch({ q: "", state: "all" }), { v: "g" })}
              </div>
              <span className="table-count" role="status">
                <span>
                  {filtered.length === ordered.length
                    ? U.plural(ordered.length, "plan")
                    : `${filtered.length} of ${U.plural(ordered.length, "plan")}`}
                </span>
                {st.active && `, updates every ${ACTIVE_PLAN_REFRESH_MS / 1000}s`}
              </span>
            </U.FilterBar>
          )}
          {U.tbl(filtered, columns, (p) => p.id, {
            cls: "research-table",
            rowCls: () => "row-clickable",
            onClick: (plan) => {
              if (!globalThis.getSelection()?.toString()) onOpenPlan(plan.id);
            },
            empty: ordered.length
              ? ["No matching plans", "Clear the search or state filter to see all research plans."]
              : [
                  "No research plans yet",
                  "Ask the assistant to plan a sweep or an experiment. Jobs start after the owner approves the plan.",
                  FlaskConical,
                ],
          })}
        </U.Panel>
      )}
    </div>
  );
}

export function ResearchPlanPage(
  p: ResearchActions & {
    planId: string;
    loadPlan: (id: string, s: AbortSignal) => Promise<T.ResearchPlan>;
    onBack: () => void;
    onOpenWorkload: (id: string) => void;
    project?: T.OrgScope;
    loadRuns?: (
      signal: AbortSignal,
    ) => Promise<Pick<T.RunSummary, "org_id" | "project_id" | "workload_id" | "workload_conflict" | "run_id">[]>;
    loadEvaluations?: (
      options: { limit: number },
      signal: AbortSignal,
    ) => Promise<{ items: Pick<T.EvaluationRunSummary, "workload_id" | "tracker_run_id">[] }>;
    onOpenRun?: (id: string) => void;
    onCompareRuns?: (ids: string[]) => void;
    onOpenEvaluation?: (workloadId: string) => void;
    refreshRevision?: number;
  },
) {
  const { planId, loadPlan, refreshRevision = 0 } = p;
  const { plan, receipt, error, active, reading, show, invalidate, reload, setError } = useLivePlan<T.ResearchPlan>(
    planId,
    loadPlan,
    {
      initial: null,
      revision: refreshRevision,
    },
  );
  const updated = useCallback(
    (next: T.ResearchStopResult) => {
      show(next);
      setError(null);
    },
    [setError, show],
  );
  const reviewRef = useRef<HTMLDivElement>(null);
  const notes = useMemo(() => (plan?.notes ? keyedNotes(plan.notes) : []), [plan?.notes]);
  // Research plans can span projects in the list. Never use another project's
  // tracker or evaluation routes to resolve a workload with the same ID.
  const inProject = Boolean(
    !error &&
      plan &&
      plan.id === planId &&
      plan.org_id === p.project?.org_id &&
      plan.project_id === p.project?.project_id,
  );
  const submitted = Array.isArray(plan?.workload_ids) ? plan.workload_ids : [];
  const tracking = Boolean(inProject && submitted.length && p.onOpenRun && p.loadRuns);
  // A new revision must clear old evidence immediately, not refresh it in the background.
  const recent = usePolledResource(p.loadRuns, {
    enabled: tracking,
    deps: [
      planId,
      p.currentSubject,
      p.project?.org_id,
      p.project?.project_id,
      JSON.stringify(submitted),
      refreshRevision,
    ],
    keepPreviousData: false,
    pollMs: active ? 30_000 : undefined,
  });
  const runs = new Map<string, Set<string>>();
  if (tracking && plan && !recent.error && Array.isArray(recent.data)) {
    for (const run of recent.data.slice(0, 200)) {
      if (
        run?.org_id !== plan.org_id ||
        run.project_id !== plan.project_id ||
        run.workload_conflict ||
        !run.workload_id ||
        !submitted.includes(run.workload_id) ||
        !isEvidenceId(run.run_id) ||
        run.run_id === "compare"
      )
        continue;
      const candidates = runs.get(run.workload_id) ?? new Set<string>();
      candidates.add(run.run_id);
      runs.set(run.workload_id, candidates);
    }
  }
  const needsBindings =
    Array.isArray(plan?.jobs) &&
    plan.jobs.some(
      (job) =>
        job.is_evaluation === true &&
        job.state !== "unknown" &&
        isEvidenceId(job.workload_id) &&
        runs.has(job.workload_id),
    );
  const { loadEvaluations } = p;
  // A retry can change the binding even when the candidate IDs are unchanged.
  // Associate one scoped list with this exact run snapshot, never a previous poll.
  const loadBindings = useMemo(() => {
    if (!needsBindings || !loadEvaluations) return undefined;
    const snapshot = recent.data;
    return async (signal: AbortSignal) => {
      const { items } = await loadEvaluations({ limit: 200 }, signal);
      const bindings = new Map<string, string | null>();
      if (Array.isArray(items)) {
        for (const item of items.slice(0, 200)) {
          if (!isEvidenceId(item?.workload_id)) continue;
          // Duplicate rows are ambiguous, including a bound and an unbound row.
          bindings.set(item.workload_id, bindings.has(item.workload_id) ? null : item.tracker_run_id);
        }
      }
      return { snapshot, bindings };
    };
  }, [needsBindings, loadEvaluations, recent.data]);
  const evaluations = usePolledResource(loadBindings, { keepPreviousData: false });

  if (receipt?.id === planId) {
    return (
      <div className="page-stack">
        {U.tb("All plans", p.onBack, undefined, { icon: ArrowLeft })}
        <ResearchStopNotice receipt={receipt} />
      </div>
    );
  }
  if (error && plan?.id !== planId) return <U.ErrorState message={error.message} onRetry={reload} />;
  if (!plan || plan.id !== planId) return <U.LoadingState label="Loading research plan" />;
  if (!Array.isArray(plan.jobs) || !Array.isArray(plan.workload_ids) || !plan.remaining || !plan.budget) {
    return <U.ErrorState message="The full research plan is unavailable." onRetry={reload} />;
  }

  const owner = Boolean(p.currentSubject && plan.subject === p.currentSubject);
  const actions = {
    plan,
    canApprove: owner,
    canStop: owner || p.canAdminister,
    stop: p.stop,
    onUpdated: updated,
    onActionStart: invalidate,
  };
  const approval = plan.approved_at
    ? `${when(plan.approved_at)}${plan.approved_by ? ` by ${plan.approved_by}` : ""}`
    : "No approval recorded";
  const { objective } = plan;
  const reviewing = owner && plan.state === "proposed";
  const baseline = plan.jobs.find((job) => job.index === 0);
  const visibleRun = (job: T.ResearchPlanJob) => {
    if (!job.workload_id || job.state === "unknown") return undefined;
    const candidates = runs.get(job.workload_id);
    if (job.is_evaluation !== true) return candidates?.values().next().value;
    if (!loadBindings || evaluations.error || evaluations.data?.snapshot !== recent.data) return undefined;
    const bound = evaluations.data?.bindings.get(job.workload_id);
    return bound && candidates?.has(bound) ? bound : undefined;
  };
  const reference = baseline && visibleRun(baseline);
  function links(job: T.ResearchPlanJob) {
    const id = job.workload_id;
    if (!id) return "-";
    const run = visibleRun(job);
    const { onOpenRun, onCompareRuns, onOpenEvaluation } = p;
    return (
      <div className="research-actions">
        {U.tb(id, () => p.onOpenWorkload(id))}
        {run && onOpenRun && U.tb(`Run ${run}`, () => onOpenRun(run))}
        {reference &&
          run &&
          reference !== run &&
          onCompareRuns &&
          U.tb("Compare with trial 0", () => onCompareRuns([reference, run]))}
        {inProject &&
          job.is_evaluation === true &&
          submitted.includes(id) &&
          isEvidenceId(id) &&
          onOpenEvaluation &&
          U.tb("Evaluation results", () => onOpenEvaluation(id))}
      </div>
    );
  }
  const trials = plan.jobs.map((job) => ({ job, score: recordedScore(job) }));
  const scored = trials.filter(({ score }) => score !== null).length;
  const metaRows: Array<[string, string | number, string?]> = [
    ["Iterates", plan.iterate ? "yes" : "no"],
    ["Round", plan.current_round],
    ...(plan.iterate ? [] : [["Approved", approval] satisfies [string, string]]),
    ["Started", when(plan.started_at)],
    ["Finished", when(plan.finished_at)],
    ...(plan.stop_reason
      ? [
          [
            plan.state === "finished" ? "Stop reason" : stopReasonLabel(plan.state),
            objectiveStops.get(plan.stop_reason) ?? plan.stop_reason,
            plan.state === "failed" ? "text-critical" : plan.state === "over_budget" ? "text-warning" : undefined,
          ] as [string, string, string?],
        ]
      : []),
  ];

  return (
    <div className="page-stack">
      <div className="tracking-meta">
        {U.tb("All plans", p.onBack, "tracking-back", { icon: ArrowLeft })}
        <MetaItem label="Plan ID" mono>
          {plan.id}
        </MetaItem>
        <MetaItem label="Project" mono>
          {plan.org_id}/{plan.project_id}
        </MetaItem>
        <MetaItem label="Owner">{plan.subject}</MetaItem>
        {active && (
          <span className="tracking-live-state tracking-live-active">
            Live, refreshes every {ACTIVE_PLAN_REFRESH_MS / 1000}s
          </span>
        )}
      </div>
      {error &&
        U.refreshWarn(`Refresh failed; showing the last reading. ${error.message}`, error, reload, {
          role: "alert",
        })}

      <section className="run-heading research-heading">
        <div>
          <h2>
            {plan.title} <ResearchStateBadge state={plan.state} />
          </h2>
          {plan.goal && <p className="research-goal">{plan.goal}</p>}
          <ul className="research-limits" aria-label="Limits">
            {budgetLimits(plan.budget).map((limit) => (
              <li key={limit}>{limit}</li>
            ))}
          </ul>
          <p className="research-budget-line">
            Workloads: {plan.payer === "project_workload_budget" ? "project workload budget" : "payer not recorded"}
            {plan.iterate &&
              (plan.iteration_payer === "configured_provider_account"
                ? ". Iteration calls: configured provider account"
                : ". Iteration calls: payer not recorded")}
          </p>
          <div className="research-actions">
            {reviewing ? U.btn("Go to review", () => reviewRef.current?.focus()) : <PlanActions {...actions} />}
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
        { aria: "Objective", title: "Objective" },
        <div className="research-meters">
          {objective ? (
            U.kvList(
              [
                [
                  "Goal",
                  `${objective.direction === "min" ? "Minimize" : "Maximize"} ${objectiveMetrics[objective.metric]}`,
                ],
                ["Target", objective.target ?? "Not set"],
                [
                  "Plateau",
                  objective.plateau_rounds === null ? "Not set" : U.plural(objective.plateau_rounds, "round"),
                ],
                ["Minimum improvement", objective.min_delta],
              ],
              "run-kv",
            )
          ) : (
            <span>No explicit objective. Any recorded trial score uses loss.</span>
          )}
        </div>,
      )}

      {plan.iterate &&
        U.region(
          {
            aria: "Iteration authorization",
            title: "Iteration authorization",
            sub: "Approval allows further research jobs under the plan owner’s identity, in this project and within the plan’s budget. It does not guarantee admission.",
          },
          <div className="research-meters">
            {U.kvList(
              [
                ["Project", `${plan.org_id}/${plan.project_id}`],
                ["Runs as", plan.subject],
                ["Approved", approval],
                ["Provider", plan.provider_id || "Not recorded"],
                ["Model", plan.model || "Not recorded"],
              ],
              "run-kv",
            )}
          </div>,
        )}

      {U.region(
        {
          aria: "Spend against budget",
          title: "Spend against budget",
          sub: "Committed includes measured or settled spend plus active reservations. Remaining budget comes from the control plane; measured usage can lag.",
        },
        <ResearchBudgetMeters plan={plan} />,
      )}

      {U.region(
        {
          aria: "Jobs",
          cls: "data-panel",
          title: "Jobs",
          sub: `${plan.jobs.length} planned, ${plan.workload_ids.length} submitted, ${plan.remaining.jobs} more allowed, ${U.plural(scored, "scored trial")}. Dataset versions are declared in the plan, not verified at runtime. Review and deployment are not automatic.`,
        },
        <div className="table-scroll">
          {tracking &&
            (recent.error ? (
              <p role="status">Tracking unavailable. {U.tb("Retry tracking", recent.reload)}</p>
            ) : (
              <p>
                Run links use the 200 most recent visible runs. Evaluation trials link only to the run reported by the
                evaluation.
              </p>
            ))}
          {loadBindings && evaluations.error && (
            <p role="status">Evaluation run links unavailable. {U.tb("Retry evaluation links", evaluations.reload)}</p>
          )}
          <table className="data-table research-jobs-table responsive-table">
            <thead>
              <tr>
                <th className="numeric">#</th>
                <th>Job</th>
                <th className="numeric">Round</th>
                <th>State</th>
                <th>Workload</th>
                <th>Objective score</th>
                <th>Dataset version</th>
                <th>Parameter changes vs. trial 0</th>
                <th>Submitted</th>
              </tr>
            </thead>
            <tbody>
              {trials.map(({ job, score }) => (
                <tr key={job.index} data-testid="research-job">
                  <td data-label="Job number" className="numeric">
                    {job.index}
                  </td>
                  <td data-label="Job">
                    <strong>{job.name}</strong>
                    {(job.error || job.failure_reason) && (
                      <small className="research-job-error">{job.error ?? job.failure_reason}</small>
                    )}
                  </td>
                  <td data-label="Round" className="numeric">
                    {job.round}
                  </td>
                  <td data-label="State">{U.statusPill(jobTone(job.state), trialState(job.state))}</td>
                  <td data-label="Workload">{links(job)}</td>
                  <td data-label="Objective score">
                    <TrialScore job={job} score={score} />
                  </td>
                  <td data-label="Dataset version">{trialDataset(job.spec)}</td>
                  <td data-label="Parameter changes vs. trial 0">
                    <TrialDeltas job={job} baseline={baseline} />
                  </td>
                  <td data-label="Submitted" className="nowrap">
                    {when(job.submitted_at)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      )}

      {reviewing && (
        <div
          className="panel research-review"
          role="group"
          aria-label="Review and approve"
          tabIndex={-1}
          ref={reviewRef}
        >
          <ResearchPlanReview key={plan.id} {...actions} approve={p.approve} stale={reading || Boolean(error)} />
        </div>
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
