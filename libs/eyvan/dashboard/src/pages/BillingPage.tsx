// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { useCallback, useMemo } from "react";

import { LoadingState } from "../components/PageState";
import { useTableSort } from "../components/ui";
import { formatSpend } from "../lib/format";
import { usePolledResource } from "../lib/usePolledResource";
import type { BillingReport, ProjectUsage } from "../types";
import * as S from "./ConnectAgentPanel";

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
  const loader = useCallback((s: AbortSignal) => Promise.all([loadBilling(s), loadUsage(s)]), [loadBilling, loadUsage]);
  const { data, errorMessage, reload, setError } = usePolledResource(loader, {
    refreshRevision,
    keepPreviousData: false,
  });
  const sort = useTableSort<SortKey>("acceleratorHours", "desc");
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
        {S.errCard(errorMessage, "Unable to read billing", { retry: () => (setError(null), reload()) })}
      </div>
    );
  }
  if (!billing || !usage) {
    return (
      <div className="page-stack">
        <LoadingState label="Reading what the fleet has run" />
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
      {S.statGrid(
        [
          ["Cell time", hours(billing.billed_seconds), `across ${billing.cells} cell(s)`, "accent"],
          ["Idle", hours(billing.idle_seconds), "provisioned, holding no lease", "warning"],
          [
            "Accrued",
            everyUnpriced ? "Not costed" : formatSpend(billing.accrued_cost),
            everyUnpriced ? "no pool declares a unit price" : "at declared unit prices",
            everyUnpriced ? "warning" : "positive",
          ],
          ["People", String(usage.subjects.length), "submitted work in this project", "accent"],
        ],
        "metric-grid metric-grid-four",
        "What the fleet has run",
      )}

      {billing.unpriced_cells > 0 && (
        <S.RegionPanel
          ariaLabel="Why cost is not reported"
          icon={S.ico(Ic.AlertTriangle, 15, "panel-header-warning")}
          title={everyUnpriced ? "Nothing here is costed" : "Some of this is not costed"}
          subtitle={`${billing.unpriced_cells} of ${billing.cells} cell(s) belong to a pool that declares no unit price`}
        >
          <p className="panel-note">
            The hours above are measured and real. The money is not: Eyvan multiplies usage by a price somebody
            declares, and with none declared every total is structurally zero — which reads exactly like a free fleet.
            Declare <code>unit_prices</code> on a pool to cost it, including <code>0</code> for capacity you hold under
            a grant, so this page can say <em>free</em> rather than <em>unknown</em>.
          </p>
        </S.RegionPanel>
      )}

      <S.RegionPanel
        ariaLabel="Usage by person"
        title="Who used what"
        subtitle="Settled leases, attributed to whoever submitted the workload"
      >
        {S.emptyOr(
          usage.subjects,
          "Nobody has submitted work yet",
          "Usage appears here once a workload settles.",
          () => (
            <div className="table-scroll">
              <table className="data-table">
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
                      <td>
                        <strong>{s.subject}</strong>
                      </td>
                      <td className="numeric">
                        {S.resCell(
                          s.workloads,
                          s.settledWorkloads !== s.workloads ? `${s.settledWorkloads} settled` : undefined,
                        )}
                      </td>
                      <td className="numeric">{s.acceleratorHours.toFixed(2)}</td>
                      <td className="numeric">{hours(s.runningSeconds)}</td>
                      <td className="numeric">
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
                        <td key={COLS[i][0]} className={i > 0 ? "numeric" : undefined}>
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
