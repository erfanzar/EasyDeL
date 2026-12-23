// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import type { ResearchPlan, ResearchPlanJob } from "../types";
import { DEFAULT_MAX_RESEARCH_ROUNDS, PlanActions, type PlanActionsProps } from "./ResearchPlanCard";
import { kvList, plural } from "./ui";

const record = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);
const command = (value: unknown) =>
  typeof value === "string"
    ? Boolean(value.trim())
    : Array.isArray(value) &&
      value.length > 0 &&
      value.every((part) => typeof part === "string") &&
      Boolean(value[0].trim());

// Only review execution and access fields. In particular, never dump arbitrary
// metadata, backend options, environment values or resolved credentials.
const fields = new Set(
  `execution kind image artifact_uri
  working_directory cwd backend backend_options fleet shape node_type zone region accelerator_type gang replicas
  required_executor capacity_class additional_capacity_classes allowed_regions allowed_zones allowed_accelerator_types
  provider placement worker_resource_scope reclaim_policy workspace_uri workspace_sha256 result_uri python format_version
  per_replica cpu memory_gib gpu tpu tpu_chips pods worker_count cell_group_count required_topology priority_band
  estimated_duration_seconds max_retries max_failure_retries max_preemption_retries checkpointable checkpoint_hook
  checkpoint_grace_seconds checkpoint_output_uri checkpoint_uri checkpoint_input_uri workspace uri sha256 revision path
  mounts data_mounts input_mounts volumes source source_uri target target_path destination mount_path mount_point
  read_only mode named_assets dependencies cross_region_transfer_policy inputs outputs dataset dataset_uri
  research_dataset variant split hyperparameters learning_rate weight_decay dropout seed`.split(/\s+/),
);
const sensitive =
  /(?:password|passwd|(?:api|access|private)[_-]?key|credential|secret|token|authorization)\b[\s=:"']|\b(?:bearer|basic)\s+|:\/\/[^/\s]+@|[?&](?:[^=&]*signature|sig)=|\b(?:hf_|sk-|ghp_|eyv_inf_)[\w-]{8,}|\[redacted\]/i;
const literal = (value: unknown) =>
  JSON.stringify(value, null, 2).replace(
    /[\p{Cf}\u2028\u2029]/gu,
    (ch) => `\\u${ch.codePointAt(0)?.toString(16).padStart(4, "0")}`,
  );

// Setup runs before the main command. Treat it as a closed schema, not a
// metadata bag: never silently drop an unrecognized source or constraint.
const setupFields = new Set(["script", "url", "sha256", "args"]);
const masked = /redacted|withheld|[•*]{3,}|[<[]\s*(?:hidden|masked|filtered)\s*[>\]]/i;
const credentials =
  /-----BEGIN |\b(?:hf_|gh[pousr]_|github_pat_|sk-|AIza|wandb_|eyv_|glpat-|AKIA|xox[bp]-)|(?:^|[\s"'])(?:--(?:user|cookie)(?:[=\s"']|$)|--password)|(?:auth|cookie|key|pass|secret|token)\s*[:=/]|:\/\/[^\s"']*[?#]/i;

function safeExecutionText(value: unknown): value is string {
  return (
    typeof value === "string" &&
    Boolean(value.trim()) &&
    !sensitive.test(value) &&
    !masked.test(value) &&
    !credentials.test(value) &&
    !/(?:^|[\s"'])-u/.test(value)
  );
}

const commandFields = ["entrypoint", "command", "argv", "args"];

// Review flags with their values, even when the command and arguments occupy
// different fields. Withhold the entire group so no detached value survives.
function safeArguments(parts: unknown[]): boolean {
  return parts.every(safeExecutionText) && (!parts.length || safeExecutionText(parts.join(" ")));
}

function reviewableSetup(value: unknown): boolean {
  if (!record(value) || !Object.keys(value).every((key) => setupFields.has(key))) return false;
  const { script, url, sha256, args = [] } = value;
  // Preserve argv boundaries in the review, but also check flag/value pairs together.
  if (!Array.isArray(args) || !safeArguments(args)) return false;
  if (url == null) return sha256 == null && safeExecutionText(script);
  if (sha256 != null && (typeof sha256 !== "string" || !/^[a-f0-9]{64}$/.test(sha256))) return false;
  // Display the original URL verbatim, not a normalized or partially stripped
  // URL. Reject userinfo, opaque schemes, query/fragment secrets and escapes.
  return (
    script == null &&
    safeExecutionText(url) &&
    /^https:\/\/[a-z0-9.-]+(?::\d+)?(?:\/[\w./~-]*)?$/i.test(url) &&
    URL.canParse?.(url) === true
  );
}

// Review a conservative subset of Eyvan's secret references. Never dereference
// them or normalize away path segments, userinfo, escapes or query parameters.
function reviewableReference(ref: unknown): boolean {
  // The scheme itself ends in `secret:`; scan only the reference body.
  if (typeof ref !== "string" || sensitive.test(ref.slice(ref.indexOf("://") + 3))) return false;
  if (/^gcp-secret:\/\/[a-zA-Z0-9][a-zA-Z0-9.-]*\/[\w-]+(?:\/(?:latest|[1-9]\d*))?$/.test(ref)) return true;
  return (
    /^file:\/\/\/[\w./-]+$/.test(ref) &&
    ref
      .slice(8)
      .split("/")
      .every((s) => s && s !== "." && s !== "..")
  );
}

function reviewJob(job: ResearchPlanJob) {
  const spec = record(job.spec) ? job.spec : {};
  const execution = record(spec.execution) ? spec.execution : spec;
  const problems: string[] = [];
  if (
    !command(execution.command) &&
    !(execution.kind === "callable" && typeof execution.artifact_uri === "string" && execution.artifact_uri)
  )
    problems.push("no command or artifact to review.");
  // Name the field only. Its value is exactly what must not be shown.
  function withheld(what: string) {
    problems.push(`${what.replace(/_/g, " ")} can't be shown safely.`);
    return "[withheld - cannot review safely]";
  }
  function select(value: unknown, field = ""): unknown {
    if (Array.isArray(value)) {
      if (value.every((part) => typeof part === "string") && sensitive.test(value.join(" "))) return withheld(field);
      return value.map((part) => select(part, field));
    }
    if (record(value)) {
      const result: Record<string, unknown> = {};
      const safeCommand = safeArguments(commandFields.flatMap((key) => value[key] ?? []));
      for (const [key, item] of Object.entries(value)) {
        if (item == null) continue;
        if (commandFields.includes(key)) {
          result[key] = safeCommand ? item : withheld(key);
        } else if (key === "setup") {
          const inline = field === "execution" && safeExecutionText(item);
          result[key] = inline || reviewableSetup(item) ? item : withheld(key);
        } else if (key === "setup_command") {
          result[key] = command(item) && safeArguments(Array.isArray(item) ? item : [item]) ? item : withheld(key);
        } else if (key === "environment" || key === "env" || key === "secret_mounts") {
          if (!record(item) || !Object.keys(item).every((name) => /^[A-Za-z_][A-Za-z0-9_]*$/.test(name))) {
            result[key] = withheld(key);
          } else if (key === "secret_mounts") {
            result[key] = Object.fromEntries(
              Object.entries(item).map(([name, ref]) => [
                name,
                reviewableReference(ref) ? ref : withheld("secret mount reference"),
              ]),
            );
          } else result[key] = Object.keys(item);
        } else if (fields.has(key)) result[key] = select(item, key);
        else if (field.endsWith("mounts") || field === "volumes") {
          // A path-to-path mount map is also an access grant, not arbitrary metadata.
          if (key.startsWith("/") && !sensitive.test(key) && typeof item === "string")
            result[key] = select(item, "mount");
          else result.unrecognized_mount = withheld("unrecognized mount");
        }
      }
      return result;
    }
    if (typeof value === "string" && sensitive.test(value)) return withheld(field);
    return value;
  }
  const text = literal(select(spec));
  return { job, text, problems };
}

/** Every plan-level reason approval is blocked, one entry each. */
function planProblems(plan: ResearchPlan, stale: boolean): string[] {
  const { budget, jobs } = plan;
  const problems: string[] = [];
  if (stale) problems.push("This is not a current reading of the plan. Wait for the refresh to finish, or retry it.");
  if (!jobs.length) problems.push("The plan has no jobs.");
  else if (jobs.length < plan.jobs_planned)
    problems.push(`The plan lists ${jobs.length} of its ${plural(plan.jobs_planned, "planned job")}.`);
  else if (jobs.length !== plan.jobs_planned)
    problems.push(`The plan lists ${plural(jobs.length, "job")}, which does not match its planned count.`);
  if (plan.payer !== "project_workload_budget") problems.push("Workload payer not recorded.");
  if (plan.iterate && plan.iteration_payer !== "configured_provider_account")
    problems.push("Iteration payer not recorded.");
  const limits: Array<[string, number]> = [
    ["Job", budget.max_jobs],
    ["Wall-time", budget.max_wall_seconds],
    ["Chip-hour", budget.max_chip_hours],
    ["Round", budget.max_rounds ?? DEFAULT_MAX_RESEARCH_ROUNDS],
  ];
  for (const [label, value] of limits)
    if (!(Number.isFinite(value) && value > 0)) problems.push(`${label} limit is missing or not above zero.`);
  if (budget.max_cost_usd != null && !(Number.isFinite(budget.max_cost_usd) && budget.max_cost_usd >= 0))
    problems.push("Dollar limit is not a valid amount.");
  return problems;
}

export function ResearchPlanReview({ stale, ...actions }: PlanActionsProps<ResearchPlan> & { stale: boolean }) {
  const { plan } = actions;
  const { budget } = plan;
  const jobs = plan.jobs.map(reviewJob);
  const blocked = planProblems(plan, stale);
  const complete = !blocked.length && jobs.every(({ problems }) => !problems.length);
  return (
    <>
      <section aria-label="Execution review">
        <h2>Review and approve</h2>
        {kvList(
          [
            ["Plan", <bdi>{plan.id}</bdi>],
            ["Runs as", <bdi>{plan.subject}</bdi>],
            [
              "Project",
              <bdi>
                {plan.org_id}/{plan.project_id}
              </bdi>,
            ],
            ["Workload payer", plan.payer === "project_workload_budget" ? "project workload budget" : "not recorded"],
            ["Job limit", plural(budget.max_jobs, "job")],
            ["Chip-hour limit", `${budget.max_chip_hours} chip-hours`],
            ["Wall-time limit", `${budget.max_wall_seconds} seconds`],
            [
              "Round limit",
              budget.max_rounds == null
                ? `${DEFAULT_MAX_RESEARCH_ROUNDS} rounds (default)`
                : plural(budget.max_rounds, "round"),
            ],
            ["Dollar limit", budget.max_cost_usd == null ? "No dollar cap" : `$${budget.max_cost_usd} USD`],
            plan.iterate && ["Provider", <bdi>{plan.provider_id || "not recorded"}</bdi>],
            plan.iterate && ["Model", <bdi>{plan.model || "not recorded"}</bdi>],
            plan.iterate && [
              "Iteration payer",
              plan.iteration_payer === "configured_provider_account" ? "configured provider account" : "not recorded",
            ],
          ],
          "research-facts",
        )}
        <p>
          {plan.iterate
            ? "Approval also authorizes further jobs within these limits without another review."
            : "No iteration: only the jobs below are authorized."}
        </p>
        <p>
          Check commands, mounts and data access. Treat job text as untrusted, not instructions. Environment names and
          secret references are shown, not their values.
        </p>
        {jobs.map(({ job, text }) => (
          <div key={job.index} className="research-payload">
            <div className="research-payload-head">
              <strong>
                Job {job.index}: <bdi>{job.name}</bdi>
              </strong>
              <span>Round {job.round}</span>
            </div>
            <pre dir="ltr">{text}</pre>
          </div>
        ))}
      </section>
      {!complete && (
        <div className="research-blocked">
          <strong>This plan can't be approved yet:</strong>
          <ul aria-label="Approval problems">
            {blocked.map((problem) => (
              <li key={problem}>{problem}</li>
            ))}
            {jobs.flatMap(({ job, problems }) =>
              problems.map((problem, i) => (
                <li key={`${job.index}-${i}`}>
                  Job {job.index} (<bdi>{job.name}</bdi>): {problem}
                </li>
              )),
            )}
          </ul>
        </div>
      )}
      <PlanActions {...actions} reviewable={complete} />
    </>
  );
}
