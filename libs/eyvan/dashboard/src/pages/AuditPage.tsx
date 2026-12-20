// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { Fragment, useMemo, useState } from "react";

import * as S from "../components/ui";
import { downloadTextFile, formatDateTime, titleCase } from "../lib/format";
import type { Section } from "../routing";
import type { AuditEvent } from "../types";

const PAGE_SIZE = 100;
const TIME_FMT = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});
const CAT_OPTS: Array<[string, string]> = [
  ["all", "All categories"],
  ...(["workload", "capacity", "policy", "budget", "system"] as const).map((c): [string, string] => [c, titleCase(c)]),
];
const SEV_OPTS: Array<[string, string]> = [
  ["all", "All severities"],
  ...(["info", "success", "warning", "critical"] as const).map((s): [string, string] => [s, titleCase(s)]),
];
const HEADERS = ["Time", "Action", "Actor", "Target", "Category", "Severity"] as const;
const CSV_COLS = [
  "timestamp",
  "action",
  "actor",
  "target",
  "category",
  "severity",
  "event_sequence",
  "request_id",
  "detail",
];

const formatAuditTime = (ts: string) => {
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? formatDateTime(ts) : TIME_FMT.format(d);
};

export function AuditPage({
  events,
  onAction,
  onOpenWorkload,
  onNavigate,
}: {
  events: AuditEvent[];
  onAction: (message: string) => void;
  onOpenWorkload?: (id: string) => void;
  onNavigate?: (s: Section) => void;
}) {
  const [f, patch] = S.useForm({ search: "", category: "all", severity: "all", limit: PAGE_SIZE });
  const [expanded, setExpanded] = useState<string | null>(events[0]?.id ?? null);
  const [copiedKey, copy] = S.useCopied(onAction, 1600);

  const { latestEvent, latestSequence } = useMemo(() => {
    let latest: AuditEvent | undefined;
    let latestMs = -Infinity;
    let seq = 0;
    for (const e of events) {
      const ms = Date.parse(e.timestamp);
      if (ms > latestMs) {
        latest = e;
        latestMs = ms;
      }
      if ((e.sequence ?? 0) > seq) seq = e.sequence ?? 0;
    }
    return { latestEvent: latest, latestSequence: seq };
  }, [events]);

  const filtered = useMemo(() => {
    const q = f.search.trim().toLowerCase();
    return events.filter(
      (e) =>
        (f.category === "all" || e.category === f.category) &&
        (f.severity === "all" || e.severity === f.severity) &&
        (!q ||
          [e.action, e.actor, e.target, e.detail, e.id, e.requestId ?? "", String(e.sequence ?? "")].some((v) =>
            v.toLowerCase().includes(q),
          )),
    );
  }, [events, f.category, f.search, f.severity]);

  const visible = useMemo(() => filtered.slice(0, f.limit), [filtered, f.limit]);

  const exportCsv = () => {
    if (!filtered.length) return;
    const rows = filtered.map((e) => [
      e.timestamp,
      e.action,
      e.actor,
      e.target,
      e.category,
      e.severity,
      String(e.sequence ?? ""),
      e.requestId ?? "",
      e.detail,
    ]);
    const csv = [CSV_COLS, ...rows].map((r) => r.map((v) => `"${v.replaceAll('"', '""')}"`).join(",")).join("\n");
    downloadTextFile("eyvan-audit-events.csv", csv, "text/csv");
    onAction(`Exported ${filtered.length} audit events`);
  };

  const targetAction = (e: AuditEvent) =>
    e.category === "workload" && onOpenWorkload && e.target
      ? () => onOpenWorkload(e.target)
      : (e.category === "policy" || e.category === "budget") && onNavigate
        ? () => onNavigate("budgets")
        : e.category === "capacity" && onNavigate
          ? () => onNavigate("fleet")
          : null;

  const copyMeta = (key: string, heading: string, value: string, label: string) => (
    <div>
      <small>{heading}</small>
      <span className="inline-meta-row">
        <code>{value}</code>
        {S.uiBtn(copiedKey === key ? Ic.Check : Ic.Copy, null, () => copy(key, value, `Copied ${label}`), "icon-sm", {
          aria: `Copy ${label}`,
          title: `Copy ${label}`,
        })}
      </span>
    </div>
  );

  return (
    <div className="page-stack">
      <S.PageHeading
        title="Audit events"
        description={
          <>
            <span>
              {latestSequence ? `Latest sequence ${latestSequence.toLocaleString()}` : S.plural(events.length, "event")}
            </span>
            {latestEvent && (
              <span className="audit-heading-meta">Last event {formatDateTime(latestEvent.timestamp)}</span>
            )}
          </>
        }
        actions={S.uiBtn(Ic.Download, "Export CSV", exportCsv, "secondary", !filtered.length)}
      />
      <S.Panel className="data-panel">
        <S.FilterBar>
          <div className="filter-group">
            {S.searchBox(
              f.search,
              (search) => patch({ search, limit: PAGE_SIZE }),
              "Search audit events",
              "Search audit events…",
            )}
            {S.srSel(
              "Filter audit category",
              f.category,
              (category) => patch({ category, limit: PAGE_SIZE }),
              CAT_OPTS,
            )}
            {S.srSel(
              "Filter audit severity",
              f.severity,
              (severity) => patch({ severity, limit: PAGE_SIZE }),
              SEV_OPTS,
            )}
            {(f.search || f.category !== "all" || f.severity !== "all") &&
              S.uiBtn(
                Ic.FilterX,
                "Clear filters",
                () => patch({ search: "", category: "all", severity: "all", limit: PAGE_SIZE }),
                "ghost-sm",
              )}
          </div>
          <span className="table-count">
            {filtered.length} of {events.length}
          </span>
        </S.FilterBar>

        {S.emptyOr(
          filtered,
          events.length ? "No audit events match" : "No audit events recorded yet",
          events.length
            ? "Change the filters to inspect another part of the decision history."
            : "Workload, capacity, policy, and budget actions will appear here as they happen.",
          () => (
            <div className="table-scroll">
              <table className="data-table audit-table">
                <thead>
                  <tr>
                    <th aria-label="Expand" />
                    {HEADERS.map((h) => (
                      <th key={h}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {visible.map((e) => {
                    const open = expanded === e.id;
                    const toggle = () => setExpanded(open ? null : e.id);
                    const nav = targetAction(e);
                    return (
                      <Fragment key={e.id}>
                        <tr
                          className={S.cx("clickable-row", open && "row-expanded")}
                          onClick={() => !globalThis.getSelection?.()?.toString() && toggle()}
                        >
                          <td>
                            <button
                              className="icon-button icon-button-small"
                              type="button"
                              aria-expanded={open}
                              aria-label={`${open ? "Collapse" : "Expand"} ${e.action}`}
                              onClick={(ev) => {
                                ev.stopPropagation();
                                toggle();
                              }}
                            >
                              {S.ico(Ic.ChevronRight, 14, S.cx("audit-caret", open && "audit-caret-open"))}
                            </button>
                          </td>
                          <td className="nowrap numeric" style={{ textAlign: "left" }} title={e.timestamp}>
                            {formatAuditTime(e.timestamp)}
                          </td>
                          <td>
                            <strong className="monospace action-name">{e.action}</strong>
                          </td>
                          <td data-label="Actor">{e.actor}</td>
                          <td data-label="Target" className="monospace audit-target-cell" title={e.target}>
                            {nav ? (
                              <button
                                type="button"
                                className="text-button monospace"
                                onClick={(ev) => {
                                  ev.stopPropagation();
                                  nav();
                                }}
                              >
                                {e.target}
                              </button>
                            ) : (
                              <span className="monospace">{e.target}</span>
                            )}
                          </td>
                          <td data-label="Category" className="audit-category">
                            {titleCase(e.category)}
                          </td>
                          <td>
                            <span className={`audit-severity audit-severity-${e.severity}`}>
                              <span className="audit-severity-dot" aria-hidden="true" />
                              {titleCase(e.severity)}
                            </span>
                          </td>
                        </tr>
                        {open && (
                          <tr className="audit-detail-row">
                            <td />
                            <td colSpan={6}>
                              <div className="audit-detail">
                                <div>
                                  <small>Decision detail</small>
                                  <p>{e.detail || "No additional detail recorded."}</p>
                                </div>
                                {copyMeta(`t-${e.id}`, "Target", e.target, "target")}
                                {e.sequence !== undefined && (
                                  <div>
                                    <small>Event sequence</small>
                                    <code>{e.sequence}</code>
                                  </div>
                                )}
                                {e.requestId && copyMeta(`r-${e.id}`, "Request ID", e.requestId, "request ID")}
                                {copyMeta(`e-${e.id}`, "Event ID", e.id, "event ID")}
                              </div>
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ),
        )}
        <div className="table-footer">
          <span>
            Showing {visible.length} of {filtered.length} matching events
          </span>
          {visible.length < filtered.length &&
            S.uiBtn(
              null,
              `Show ${Math.min(PAGE_SIZE, filtered.length - visible.length)} more`,
              () => patch({ limit: f.limit + PAGE_SIZE }),
              "ghost-sm",
            )}
        </div>
      </S.Panel>
    </div>
  );
}
