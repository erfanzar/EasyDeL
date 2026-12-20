// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as U from "../components/ui";
import { formatDurationSeconds, knownPercent } from "../lib/format";
import type { ResearchPlan, ResearchPlanSummary } from "../types";

type BudgetKind = "chip-hours" | "cost";
type Amount = number | null;

const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 6 });
const chipHours = new Intl.NumberFormat("en-US", { maximumFractionDigits: 6 });
const amount = (value: number | null | undefined): Amount =>
  typeof value === "number" && Number.isFinite(value) ? value : null;
const formatUsd = (value: Amount) => {
  if (value === null) return "unknown";
  if (value !== 0 && Math.abs(value) < 1e-6) return `${value.toExponential(2)} USD`;
  return usd.format(value);
};
const formatChips = (value: Amount) => {
  if (value === null) return "unknown";
  if (value !== 0 && Math.abs(value) < 1e-6) return value.toExponential(2);
  return chipHours.format(value);
};
const chipUnit = (value: Amount) => (value === 1 ? "chip-hour" : "chip-hours");

function account(plan: ResearchPlanSummary, kind: BudgetKind, compact = false) {
  const cost = kind === "cost",
    incomplete = cost && plan.spent.price_coverage_complete === false,
    limit = amount(cost ? plan.budget.max_cost_usd : plan.budget.max_chip_hours),
    primary = amount(cost ? plan.spent.settled_cost_usd : plan.spent.chip_hours),
    reserved = amount(cost ? plan.spent.reserved_cost_usd : plan.spent.reserved_chip_hours),
    remaining = incomplete ? null : amount(cost ? plan.remaining?.cost_usd : plan.remaining?.chip_hours),
    subtotal = primary === null || reserved === null ? null : amount(primary + reserved),
    reported = cost ? plan.committed?.cost_usd : plan.committed?.chip_hours,
    committed = reported === undefined ? subtotal : amount(reported),
    overshoot = cost ? plan.measured_overshoot?.settled_cost_usd : plan.measured_overshoot?.chip_hours,
    uncapped = cost && plan.budget.max_cost_usd === null,
    format = cost ? formatUsd : formatChips,
    primaryLabel = cost ? "Settled" : "Measured";
  // Even an incomplete reading can establish a lower bound, but not a committed total.
  const recorded = committed ?? (incomplete ? subtotal : null) ?? primary ?? reserved;
  let overrun: string | null = null;
  if (recorded !== null && limit !== null) {
    const excess = recorded - limit;
    const roundoff = committed !== null && primary !== 0 && reserved !== 0 ? Math.abs(recorded) * Number.EPSILON : 0;
    if (excess > roundoff) {
      const units = cost ? formatUsd(excess) : `${formatChips(excess)} ${chipUnit(excess)}`;
      overrun = `${committed === null ? "Overrun" : "Commitment overrun"}: ${incomplete || committed === null ? "at least " : ""}${units}`;
    }
  }
  const limitText = format(limit);
  const measuredText = compact
    ? `${format(primary)} / ${limitText}`
    : `${format(primary)} of ${limitText} ${chipUnit(limit)}`;
  const spendText = (value: Amount) => {
    if (!incomplete) return format(value);
    return value === null || value === 0 ? "unknown" : `at least ${format(value)}`;
  };
  return {
    limit,
    used: incomplete ? null : (committed ?? primary),
    usedLabel: committed === null ? primaryLabel.toLowerCase() : "committed",
    overrun,
    notice: incomplete ? "Some prices are missing; USD totals are incomplete." : null,
    rows: [
      ...(cost ? [["Ceiling", uncapped ? "Not set" : limitText]] : []),
      [primaryLabel, cost ? spendText(primary) : measuredText],
      ["Reserved", spendText(reserved)],
      ["Committed", spendText(committed ?? (incomplete ? subtotal : null))],
      ["Remaining", uncapped && remaining === null ? "Not applicable" : format(remaining)],
      ...(overshoot !== undefined
        ? [[cost ? "Settled cost overshoot" : "Measured overshoot", format(incomplete ? null : amount(overshoot))]]
        : []),
    ],
  };
}

export function ResearchBudgetCell({ plan, kind }: { plan: ResearchPlanSummary; kind: BudgetKind }) {
  const fields = account(plan, kind, true);
  return (
    <>
      {fields.rows.map(([label, text]) => (
        <small key={label} className="run-id">
          {label} {text}
        </small>
      ))}
      {fields.overrun && <small className="run-id text-warning">{fields.overrun}</small>}
      {fields.notice && <small className="run-id text-warning">{fields.notice}</small>}
    </>
  );
}

function budgetProgress(used: Amount, limit: Amount, label: string) {
  const value = used === null || limit === null ? null : limit === 0 && used > 0 ? 100 : knownPercent(used, limit);
  const tone =
    used !== null && limit !== null && used >= limit ? "red" : value !== null && value >= 80 ? "amber" : "accent";
  return U.progress(value, label, tone);
}

function SpendMeter({ plan, kind }: { plan: ResearchPlan; kind: BudgetKind }) {
  const { limit, used, usedLabel, overrun, notice, rows } = account(plan, kind);
  const chips = kind === "chip-hours";
  const title = chips ? "Chip-hours" : "Cost (USD)";
  return (
    <div className="research-meter" role="group" aria-label={chips ? "Chip-hour accounting" : "Cost accounting (USD)"}>
      <strong>{title}</strong>
      {U.kvList(
        rows.map(([label, text]) => [label, text, "numeric"]),
        "run-kv",
      )}
      {limit !== null && budgetProgress(used, limit, `${title} ${usedLabel}`)}
      {overrun && <strong className="text-warning">{overrun}</strong>}
      {notice && <small className="text-warning">{notice}</small>}
    </div>
  );
}

export function ResearchBudgetMeters({ plan }: { plan: ResearchPlan }) {
  const { spent, budget } = plan;
  const elapsed = plan.started_at
    ? Math.max(0, ((plan.finished_at ? Date.parse(plan.finished_at) : Date.now()) - Date.parse(plan.started_at)) / 1000)
    : 0;
  const meters: Array<[string, number, number, string]> = [
    ["Jobs", spent.jobs_submitted, budget.max_jobs, `${spent.jobs_submitted} of ${budget.max_jobs} submitted`],
    [
      "Wall time",
      elapsed,
      budget.max_wall_seconds,
      `${plan.started_at ? formatDurationSeconds(elapsed) : "not started"} of ${formatDurationSeconds(budget.max_wall_seconds)}`,
    ],
  ];
  if (budget.max_rounds != null)
    meters.push(["Rounds", spent.rounds, budget.max_rounds, `${spent.rounds} of ${budget.max_rounds}`]);

  return (
    <div className="research-meters">
      <SpendMeter plan={plan} kind="chip-hours" />
      <SpendMeter plan={plan} kind="cost" />
      {meters.map(([label, used, limit, detail]) => (
        <div key={label} className="research-meter">
          <div className="research-meter-head">
            <span>{label}</span>
            <span className="numeric">{detail}</span>
          </div>
          {budgetProgress(used, limit, `${label} used`)}
        </div>
      ))}
    </div>
  );
}
