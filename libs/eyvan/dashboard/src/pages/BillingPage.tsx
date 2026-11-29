// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { AlertTriangle, ArrowDown, ArrowUp } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { EmptyState } from "../components/EmptyState";
import { ErrorCard } from "../components/ErrorCard";
import { MetricCard } from "../components/MetricCard";
import { LoadingState } from "../components/PageState";
import { formatSpend } from "../lib/format";
import type { BillingReport, ProjectUsage } from "../types";

interface BillingPageProps {
  loadBilling: (signal: AbortSignal) => Promise<BillingReport>;
  loadUsage: (signal: AbortSignal) => Promise<ProjectUsage>;
  refreshRevision?: number;
}

/** Hours rendered the way somebody reads a bill, not as raw seconds. */
function hours(seconds: number | undefined): string {
  if (!seconds) return "0h";
  const value = seconds / 3600;
  return value < 1 ? `${Math.round(seconds / 60)}m` : `${value.toFixed(1)}h`;
}

type BillingSortKey = "subject" | "workloads" | "acceleratorHours" | "runningSeconds" | "settledCost";

export function BillingPage({ loadBilling, loadUsage, refreshRevision = 0 }: BillingPageProps) {
  const [billing, setBilling] = useState<BillingReport | null>(null);
  const [usage, setUsage] = useState<ProjectUsage | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [retryRevision, setRetryRevision] = useState(0);
  const [sortBy, setSortBy] = useState<BillingSortKey>("acceleratorHours");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const loadersRef = useRef<{ loadBilling: typeof loadBilling; loadUsage: typeof loadUsage } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const scopeChanged =
      !loadersRef.current ||
      loadersRef.current.loadBilling !== loadBilling ||
      loadersRef.current.loadUsage !== loadUsage;
    loadersRef.current = { loadBilling, loadUsage };
    if (scopeChanged) {
      setBilling(null);
      setUsage(null);
    }
    setError(null);
    Promise.all([loadBilling(controller.signal), loadUsage(controller.signal)])
      .then(([bill, use]) => {
        if (controller.signal.aborted) return;
        setBilling(bill);
        setUsage(use);
      })
      .catch((failure: unknown) => {
        if (controller.signal.aborted) return;
        setError(failure instanceof Error ? failure : new Error("Could not read billing"));
      });
    return () => controller.abort();
  }, [loadBilling, loadUsage, refreshRevision, retryRevision]);

  const sortedSubjects = useMemo(() => {
    const subjects = usage?.subjects ?? [];
    const dir = sortDir === "asc" ? 1 : -1;
    return [...subjects].sort((a, b) => {
      if (sortBy === "subject") return a.subject.localeCompare(b.subject) * dir;
      return ((a[sortBy] ?? 0) - (b[sortBy] ?? 0)) * dir;
    });
  }, [sortBy, sortDir, usage?.subjects]);

  const totals = useMemo(() => {
    const subjects = usage?.subjects ?? [];
    return subjects.reduce(
      (acc, item) => ({
        workloads: acc.workloads + item.workloads,
        settledWorkloads: acc.settledWorkloads + item.settledWorkloads,
        acceleratorHours: acc.acceleratorHours + item.acceleratorHours,
        runningSeconds: acc.runningSeconds + item.runningSeconds,
        settledCost: acc.settledCost + item.settledCost,
        unpricedLeases: acc.unpricedLeases + item.unpricedLeases,
      }),
      {
        workloads: 0,
        settledWorkloads: 0,
        acceleratorHours: 0,
        runningSeconds: 0,
        settledCost: 0,
        unpricedLeases: 0,
      },
    );
  }, [usage?.subjects]);

  const toggleSort = (key: BillingSortKey) => {
    if (sortBy === key) {
      setSortDir((current) => (current === "asc" ? "desc" : "asc"));
    } else {
      setSortBy(key);
      setSortDir(key === "subject" ? "asc" : "desc");
    }
  };
  const ariaSort = (key: BillingSortKey): "ascending" | "descending" | "none" =>
    sortBy === key ? (sortDir === "asc" ? "ascending" : "descending") : "none";
  const sortIcon = (key: BillingSortKey) =>
    sortBy !== key ? null : sortDir === "asc" ? (
      <ArrowUp size={11} aria-hidden="true" />
    ) : (
      <ArrowDown size={11} aria-hidden="true" />
    );

  if (error) {
    return (
      <div className="page-stack">
        <ErrorCard
          error={error}
          context={{ fallbackTitle: "Unable to read billing" }}
          actions={[{ label: "Retry", onClick: () => setRetryRevision((value) => value + 1) }]}
        />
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

  // The distinction this page exists to make. Eyvan measures hours whether or
  // not anybody declared a price, so a zero cost beside real hours means "no
  // price is declared", never "this was free" -- and a fleet running on a
  // research grant looks identical to one nobody has costed until it is said.
  const unpriced = billing.unpriced_cells > 0;
  const everyCellUnpriced = billing.unpriced_cells >= billing.cells && billing.cells > 0;

  return (
    <div className="page-stack">
      <section className="metric-grid metric-grid-four" aria-label="What the fleet has run">
        <MetricCard
          label="Cell time"
          value={hours(billing.billed_seconds)}
          detail={`across ${billing.cells} cell(s)`}
          tone="accent"
        />
        <MetricCard
          label="Idle"
          value={hours(billing.idle_seconds)}
          detail="provisioned, holding no lease"
          tone="warning"
        />
        <MetricCard
          label="Accrued"
          value={everyCellUnpriced ? "Not costed" : formatSpend(billing.accrued_cost)}
          detail={everyCellUnpriced ? "no pool declares a unit price" : "at declared unit prices"}
          tone={everyCellUnpriced ? "warning" : "positive"}
        />
        <MetricCard
          label="People"
          value={String(usage.subjects.length)}
          detail="submitted work in this project"
          tone="accent"
        />
      </section>

      {unpriced && (
        <section className="panel data-panel" aria-label="Why cost is not reported">
          <div className="panel-header">
            <AlertTriangle className="panel-header-warning" size={15} aria-hidden="true" />
            <div>
              <h2>{everyCellUnpriced ? "Nothing here is costed" : "Some of this is not costed"}</h2>
              <p>
                {billing.unpriced_cells} of {billing.cells} cell(s) belong to a pool that declares no unit price
              </p>
            </div>
          </div>
          <p className="panel-note">
            The hours above are measured and real. The money is not: Eyvan multiplies usage by a price somebody
            declares, and with none declared every total is structurally zero — which reads exactly like a free fleet.
            Declare <code>unit_prices</code> on a pool to cost it, including <code>0</code> for capacity you hold under
            a grant, so this page can say <em>free</em> rather than <em>unknown</em>.
          </p>
        </section>
      )}

      <section className="panel data-panel" aria-label="Usage by person">
        <div className="panel-header">
          <div>
            <h2>Who used what</h2>
            <p>Settled leases, attributed to whoever submitted the workload</p>
          </div>
        </div>
        {usage.subjects.length === 0 ? (
          <EmptyState title="Nobody has submitted work yet" detail="Usage appears here once a workload settles." />
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th aria-sort={ariaSort("subject")}>
                    <button type="button" className="sortable-th-btn" onClick={() => toggleSort("subject")}>
                      Person {sortIcon("subject")}
                    </button>
                  </th>
                  <th className="numeric" aria-sort={ariaSort("workloads")}>
                    <button
                      type="button"
                      className="sortable-th-btn sortable-th-numeric"
                      onClick={() => toggleSort("workloads")}
                    >
                      Workloads {sortIcon("workloads")}
                    </button>
                  </th>
                  <th className="numeric" aria-sort={ariaSort("acceleratorHours")}>
                    <button
                      type="button"
                      className="sortable-th-btn sortable-th-numeric"
                      onClick={() => toggleSort("acceleratorHours")}
                    >
                      Accelerator hours {sortIcon("acceleratorHours")}
                    </button>
                  </th>
                  <th className="numeric" aria-sort={ariaSort("runningSeconds")}>
                    <button
                      type="button"
                      className="sortable-th-btn sortable-th-numeric"
                      onClick={() => toggleSort("runningSeconds")}
                    >
                      Wall time {sortIcon("runningSeconds")}
                    </button>
                  </th>
                  <th className="numeric" aria-sort={ariaSort("settledCost")}>
                    <button
                      type="button"
                      className="sortable-th-btn sortable-th-numeric"
                      onClick={() => toggleSort("settledCost")}
                    >
                      Cost {sortIcon("settledCost")}
                    </button>
                  </th>
                </tr>
              </thead>
              <tbody>
                {sortedSubjects.map((subject) => (
                  <tr key={subject.subject}>
                    <td>
                      <strong>{subject.subject}</strong>
                    </td>
                    <td className="numeric">
                      <span className="resource-cell">
                        <strong>{subject.workloads}</strong>
                        {subject.settledWorkloads !== subject.workloads && (
                          <small>{subject.settledWorkloads} settled</small>
                        )}
                      </span>
                    </td>
                    <td className="numeric">{subject.acceleratorHours.toFixed(2)}</td>
                    <td className="numeric">{hours(subject.runningSeconds)}</td>
                    {/* Zero beside real hours is a missing price, not a free
                        run, and saying so here is the whole point of the page. */}
                    <td className="numeric">
                      {subject.unpricedLeases > 0 ? (
                        <span className="resource-cell">
                          <strong>{subject.settledCost > 0 ? formatSpend(subject.settledCost) : "Not costed"}</strong>
                          <small>
                            {subject.settledCost > 0
                              ? `+ ${subject.unpricedLeases} unpriced lease(s)`
                              : `${subject.unpricedLeases} unpriced lease(s)`}
                          </small>
                        </span>
                      ) : (
                        formatSpend(subject.settledCost)
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
              {sortedSubjects.length > 1 && (
                <tfoot>
                  <tr className="table-totals-row">
                    <td>
                      <strong>Total ({sortedSubjects.length})</strong>
                    </td>
                    <td className="numeric">
                      <strong>{totals.workloads}</strong>
                    </td>
                    <td className="numeric">
                      <strong>{totals.acceleratorHours.toFixed(2)}</strong>
                    </td>
                    <td className="numeric">
                      <strong>{hours(totals.runningSeconds)}</strong>
                    </td>
                    <td className="numeric">
                      <strong>
                        {totals.unpricedLeases > 0
                          ? totals.settledCost > 0
                            ? `${formatSpend(totals.settledCost)} + ${totals.unpricedLeases} unpriced`
                            : "Not costed"
                          : formatSpend(totals.settledCost)}
                      </strong>
                    </td>
                  </tr>
                </tfoot>
              )}
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
