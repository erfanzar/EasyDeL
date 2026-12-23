// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useMemo } from "react";

import * as S from "../components/ui";
import { formatSpend } from "../lib/format";
import "../styles/governance.css";
import type { BillingReport, ProjectUsage } from "../types";

type SortKey = "subject" | "workloads" | "acceleratorHours" | "runningSeconds" | "settledCost";

const COLS: ReadonlyArray<[SortKey, string, boolean]> = [
  ["subject", "User", false],
  ["workloads", "Workloads", true],
  ["acceleratorHours", "Accelerator hours", true],
  ["runningSeconds", "Wall time", true],
  ["settledCost", "Cost", true],
];

const PRICE_EXAMPLE = `pools:
  my-pool:
    unit_prices:
      tpu: 1.25
      cpu: 0
      memory_gib: 0`;

const hours = (s?: number) => (!s ? "0h" : s < 3600 ? `${Math.round(s / 60)}m` : `${(s / 3600).toFixed(1)}h`);

export function BillingPage({
  loadBilling,
  loadUsage,
  refreshRevision = 0,
}: {
  loadBilling: (signal: AbortSignal) => Promise<BillingReport>;
  loadUsage: (signal: AbortSignal) => Promise<ProjectUsage>;
  refreshRevision?: number;
}) {
  const { data, errorMessage, reload, setError } = S.useQuery(
    (s) => Promise.all([loadBilling(s), loadUsage(s)]),
    [loadBilling, loadUsage],
    { rev: refreshRevision, keep: false },
  );
  const sort = S.useTableSort<SortKey>("acceleratorHours", "desc");
  const [billing, usage] = data ?? [];

  const { sorted, totals } = useMemo(() => {
    const subjects = usage?.subjects ?? [];
    const dir = sort.dir === "asc" ? 1 : -1;
    const sorted = [...subjects].sort((a, b) =>
      sort.key === "subject"
        ? a.subject.localeCompare(b.subject) * dir
        : ((a[sort.key] ?? 0) - (b[sort.key] ?? 0)) * dir,
    );
    const totals = { workloads: 0, acceleratorHours: 0, runningSeconds: 0, settledCost: 0, unpricedLeases: 0 };
    for (const s of subjects) {
      totals.workloads += s.workloads;
      totals.acceleratorHours += s.acceleratorHours;
      totals.runningSeconds += s.runningSeconds;
      totals.settledCost += s.settledCost;
      totals.unpricedLeases += s.unpricedLeases;
    }
    return { sorted, totals };
  }, [sort.dir, sort.key, usage?.subjects]);

  if (errorMessage) {
    return (
      <div className="page-stack">
        {S.errCard(errorMessage, "Unable to read billing", {
          retry: () => {
            setError(null);
            reload();
          },
        })}
      </div>
    );
  }
  if (!billing || !usage) {
    return (
      <div className="page-stack">
        <S.LoadingState label="Reading what the fleet has run" />
      </div>
    );
  }

  const everyUnpriced = billing.unpriced_cells >= billing.cells && billing.cells > 0;
  /** The plane counts a lease as uncosted while it is still running too, so only blame prices when some are missing. */
  const leaseCost = ({ settledCost, unpricedLeases }: { settledCost: number; unpricedLeases: number }) =>
    unpricedLeases === 0
      ? formatSpend(settledCost)
      : settledCost > 0
        ? S.resCell(formatSpend(settledCost), `${S.plural(unpricedLeases, "lease")} with no cost recorded`)
        : billing.unpriced_cells > 0
          ? "No price set"
          : "No cost recorded";
  const footer = [
    `Total (${sorted.length})`,
    totals.workloads,
    totals.acceleratorHours.toFixed(2),
    hours(totals.runningSeconds),
    leaseCost(totals),
  ];
  const SortIcon = sort.dir === "asc" ? Ic.ArrowUp : Ic.ArrowDown;

  return (
    <div className="page-stack">
      <section className="billing-summary billing-fleet" aria-label="What the fleet has run">
        <h2>Whole fleet</h2>
        <div className="billing-headline">
          <span className="billing-headline-label">Fleet cost, all time</span>
          <strong className={S.cx("billing-headline-value", everyUnpriced && "billing-headline-unpriced")}>
            {everyUnpriced ? "No price set" : formatSpend(billing.accrued_cost)}
          </strong>
        </div>
        <dl className="billing-facts">
          <div>
            <dt>Cell time</dt>
            <dd>{hours(billing.billed_seconds)}</dd>
            <small>{billing.cells == null ? "All time" : `${S.plural(billing.cells, "cell")} ever metered`}</small>
          </div>
          <div>
            <dt>Idle</dt>
            <dd>{hours(billing.idle_seconds)}</dd>
            <small>Cell time with no lease</small>
          </div>
        </dl>
      </section>

      {billing.unpriced_cells > 0 && (
        <section className="billing-notice" aria-label="Missing prices">
          {S.ico(Ic.AlertTriangle, 16)}
          <div>
            <strong>{everyUnpriced ? "No prices set" : "Some prices are not set"}</strong>
            <p>
              {everyUnpriced
                ? "Hours are recorded, but cost is unknown."
                : `${billing.unpriced_cells.toLocaleString()} of ${S.plural(billing.cells, "cell")} have no price, so the cost shown leaves them out.`}{" "}
              Add <code>unit_prices</code> to each pool in your fleet config. Use <code>0</code> for free machines.
            </p>
            <details className="policy-help">
              <summary>How to set prices</summary>
              <p>Give the hourly price of one chip, one CPU core and one GiB of memory:</p>
              <pre>{PRICE_EXAMPLE}</pre>
              <p>
                Then apply the file again with <code>eyvan up fleet.yaml</code>.
              </p>
            </details>
          </div>
        </section>
      )}

      <S.RegionPanel
        ariaLabel="This project"
        title="This project"
        subtitle="Usage by user, all time. Hours and cost are added when a lease finishes."
      >
        {S.emptyOr(
          usage.subjects,
          "Nobody has submitted work yet",
          "Usage appears here once a workload finishes.",
          () => (
            <div className="table-scroll">
              <S.CompactSort
                label="Sort usage by"
                sort={sort}
                columns={COLS.map(([sortKey, label]) => ({
                  sortKey,
                  label,
                  defaultSortDir: sortKey === "subject" ? "asc" : "desc",
                }))}
              />
              <table className="data-table responsive-table">
                <thead>
                  <tr>
                    {COLS.map(([key, label, num]) => {
                      const active = sort.key === key;
                      return (
                        <th
                          key={key}
                          className={num ? "numeric" : undefined}
                          aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}
                        >
                          <button
                            type="button"
                            className={S.cx("sortable-th-btn", num && "sortable-th-numeric")}
                            onClick={() => sort.toggle(key, key === "subject" ? "asc" : "desc")}
                          >
                            {label} {active && S.ico(SortIcon, 11)}
                          </button>
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  {sorted.map((s) => (
                    <tr key={s.subject}>
                      <td data-label={COLS[0][1]}>
                        <strong>{s.subject}</strong>
                      </td>
                      <td data-label={COLS[1][1]} className="numeric">
                        {S.resCell(
                          s.workloads,
                          s.settledWorkloads !== s.workloads ? `${s.settledWorkloads} finished` : undefined,
                        )}
                      </td>
                      <td data-label={COLS[2][1]} className="numeric">
                        {s.acceleratorHours.toFixed(2)}
                      </td>
                      <td data-label={COLS[3][1]} className="numeric">
                        {hours(s.runningSeconds)}
                      </td>
                      <td data-label={COLS[4][1]} className="numeric">
                        {leaseCost(s)}
                      </td>
                    </tr>
                  ))}
                </tbody>
                {sorted.length > 1 && (
                  <tfoot>
                    <tr className="table-totals-row">
                      {footer.map((val, i) => (
                        <td data-label={COLS[i][1]} key={COLS[i][0]} className={i > 0 ? "numeric" : undefined}>
                          <strong>{val}</strong>
                        </td>
                      ))}
                    </tr>
                  </tfoot>
                )}
              </table>
            </div>
          ),
        )}
      </S.RegionPanel>
    </div>
  );
}
