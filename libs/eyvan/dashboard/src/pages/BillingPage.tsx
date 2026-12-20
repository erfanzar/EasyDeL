// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useMemo } from "react";

import * as S from "../components/ui";
import { formatSpend } from "../lib/format";
import type { BillingReport, ProjectUsage } from "../types";

type SortKey = "subject" | "workloads" | "acceleratorHours" | "runningSeconds" | "settledCost";

const COLS: ReadonlyArray<[SortKey, string, boolean]> = [
  ["subject", "Person", false],
  ["workloads", "Workloads", true],
  ["acceleratorHours", "Accelerator hours", true],
  ["runningSeconds", "Wall time", true],
  ["settledCost", "Cost", true],
];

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
  const totalCost =
    totals.unpricedLeases > 0
      ? totals.settledCost > 0
        ? `${formatSpend(totals.settledCost)} + ${totals.unpricedLeases} unpriced`
        : "Not costed"
      : formatSpend(totals.settledCost);
  const footer = [
    `Total (${sorted.length})`,
    totals.workloads,
    totals.acceleratorHours.toFixed(2),
    hours(totals.runningSeconds),
    totalCost,
  ];
  const SortIcon = sort.dir === "asc" ? Ic.ArrowUp : Ic.ArrowDown;

  return (
    <div className="page-stack">
      <section className="billing-summary" aria-label="What the fleet has run">
        <div className="billing-headline">
          <span className="billing-headline-label">Accrued this period</span>
          <strong className={S.cx("billing-headline-value", everyUnpriced && "billing-headline-unpriced")}>
            {everyUnpriced ? "Not costed" : formatSpend(billing.accrued_cost)}
          </strong>
          <span className="billing-headline-note">
            {everyUnpriced ? "No pool declares a unit price" : "At declared unit prices"}
          </span>
        </div>
        <dl className="billing-facts">
          <div>
            <dt>Cell time</dt>
            <dd>{hours(billing.billed_seconds)}</dd>
            <small>{billing.cells == null ? "Across the fleet" : `Across ${S.plural(billing.cells, "cell")}`}</small>
          </div>
          <div>
            <dt>Idle</dt>
            <dd>{hours(billing.idle_seconds)}</dd>
            <small>Provisioned, holding no lease</small>
          </div>
          <div>
            <dt>People</dt>
            <dd>{usage.subjects.length}</dd>
            <small>Submitted work in this project</small>
          </div>
        </dl>
      </section>

      {billing.unpriced_cells > 0 && (
        <S.RegionPanel
          ariaLabel="Why cost is not reported"
          icon={S.ico(Ic.AlertTriangle, 15, "panel-header-warning")}
          title={everyUnpriced ? "Nothing here is costed" : "Some of this is not costed"}
          subtitle={`Missing unit prices for ${billing.unpriced_cells} of ${S.plural(billing.cells, "cell")}`}
        >
          <p className="panel-note">
            Eyvan records usage hours even when a pool has no price. To calculate costs, set <code>unit_prices</code>
            on the pool. Use <code>0</code> for free capacity.
          </p>
        </S.RegionPanel>
      )}

      <S.RegionPanel
        ariaLabel="Usage by person"
        title="Usage by person"
        subtitle="Settled leases grouped by workload submitter"
      >
        {S.emptyOr(
          usage.subjects,
          "Nobody has submitted work yet",
          "Usage appears here once a workload settles.",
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
                          s.settledWorkloads !== s.workloads ? `${s.settledWorkloads} settled` : undefined,
                        )}
                      </td>
                      <td data-label={COLS[2][1]} className="numeric">
                        {s.acceleratorHours.toFixed(2)}
                      </td>
                      <td data-label={COLS[3][1]} className="numeric">
                        {hours(s.runningSeconds)}
                      </td>
                      <td data-label={COLS[4][1]} className="numeric">
                        {s.unpricedLeases > 0
                          ? S.resCell(
                              s.settledCost > 0 ? formatSpend(s.settledCost) : "Not costed",
                              `${s.settledCost > 0 ? `+ ${s.unpricedLeases}` : s.unpricedLeases} unpriced lease(s)`,
                            )
                          : formatSpend(s.settledCost)}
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
