// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import * as Ic from "lucide-react";
import { Fragment, useMemo, useState } from "react";

import { EmptyWithAction } from "../components/EmptyWithAction";
import * as S from "../components/ui";
import { downloadTextFile, formatDateTime, titleCase } from "../lib/format";
import { eventLabel, isSystemActor } from "../lib/status";
import type { Section } from "../routing";
import "../styles/governance.css";
import type { AuditEvent } from "../types";

const PAGE_SIZE = 25;
/** `listAuditEvents` asks the plane for this many; fewer means every event is here. */
const LOAD_LIMIT = 1000;
const TIME_FMT = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});
type ActorFilter = "people" | "controller" | "all";
const ACTOR_OPTS: ReadonlyArray<readonly [ActorFilter, string]> = [
  ["people", "People"],
  ["controller", "Controller"],
  ["all", "All"],
];
const CAT_OPTS: Array<[string, string]> = [
  ["all", "All categories"],
  ...(["workload", "capacity", "policy", "budget", "system"] as const).map((c): [string, string] => [c, titleCase(c)]),
];
const SEV_OPTS: Array<[string, string]> = [
  ["all", "All severities"],
  ...(["info", "success", "warning", "critical"] as const).map((s): [string, string] => [s, titleCase(s)]),
];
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
const INIT = { search: "", category: "all", severity: "all", actor: "people" as ActorFilter, offset: 0 };

const formatAuditTime = (ts: string) => {
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? formatDateTime(ts) : TIME_FMT.format(d);
};
const newestFirst = (a: AuditEvent, b: AuditEvent) =>
  Date.parse(b.timestamp) - Date.parse(a.timestamp) || (b.sequence ?? 0) - (a.sequence ?? 0);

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
  const [f, patch] = S.useForm(INIT);
  const [expanded, setExpanded] = useState<string | null>(null);
  const [copiedKey, copy] = S.useCopied(onAction, 1600);
  const filterBy = (next: Partial<typeof INIT>) => patch({ ...next, offset: 0 });

  const sorted = useMemo(() => [...events].sort(newestFirst), [events]);
  /** Everything the other filters keep, so an empty actor view can say what it is hiding. */
  const matches = useMemo(() => {
    const q = f.search.trim().toLowerCase();
    return sorted.filter(
      (e) =>
        (f.category === "all" || e.category === f.category) &&
        (f.severity === "all" || e.severity === f.severity) &&
        (!q ||
          [
            e.action,
            eventLabel(e.action),
            e.actor,
            e.target,
            e.detail,
            e.id,
            e.requestId ?? "",
            String(e.sequence ?? ""),
          ].some((v) => v.toLowerCase().includes(q))),
    );
  }, [sorted, f.category, f.search, f.severity]);
  const filtered = useMemo(
    () => (f.actor === "all" ? matches : matches.filter((e) => isSystemActor(e.actor) === (f.actor === "controller"))),
    [matches, f.actor],
  );
  const offset = Math.min(f.offset, Math.max(0, Math.ceil(filtered.length / PAGE_SIZE) - 1) * PAGE_SIZE);
  const visible = filtered.slice(offset, offset + PAGE_SIZE);

  const exportCsv = () => {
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

  const copyRow = (key: string, heading: string, value: string, label: string): S.KvRow => [
    heading,
    <span className="event-copy" key={key}>
      <code>{value}</code>
      {S.uiBtn(copiedKey === key ? Ic.Check : Ic.Copy, null, () => copy(key, value, `Copied ${label}`), "icon-sm", {
        aria: `Copy ${label}`,
        title: `Copy ${label}`,
      })}
    </span>,
  ];

  const emptyState = () => {
    if (!events.length)
      return S.empty(
        "No audit events recorded yet",
        "Workload, capacity, policy, and budget actions will appear here as they happen.",
      );
    if (matches.length)
      return (
        <EmptyWithAction
          title={f.actor === "people" ? "No events from people" : "No events from the controller"}
          detail={
            f.actor === "people"
              ? `${S.plural(matches.length, "event")} from the controller ${matches.length === 1 ? "is" : "are"} hidden by this filter.`
              : `${S.plural(matches.length, "event")} from people ${matches.length === 1 ? "is" : "are"} hidden by this filter.`
          }
        >
          {S.uiBtn(null, "Show all events", () => filterBy({ actor: "all" }))}
        </EmptyWithAction>
      );
    return (
      <EmptyWithAction title="No audit events match" detail="Change or clear the filters to see other events.">
        {S.uiBtn(null, "Clear filters", () => patch(INIT))}
      </EmptyWithAction>
    );
  };

  return (
    <div className="page-stack">
      <S.PageHeading
        title="Audit events"
        description={
          events.length >= LOAD_LIMIT
            ? `Latest ${events.length.toLocaleString()} events loaded`
            : S.plural(events.length, "event")
        }
        actions={S.uiBtn(Ic.Download, "Export CSV", exportCsv, "secondary", !filtered.length)}
      />
      <S.Panel className="data-panel">
        <S.FilterBar>
          <div className="filter-group">
            {S.segmented("Filter by actor", f.actor, (actor) => filterBy({ actor }), ACTOR_OPTS)}
            {S.searchBox(f.search, (search) => filterBy({ search }), "Search audit events", "Search audit events…")}
            {S.srSel("Filter audit category", f.category, (category) => filterBy({ category }), CAT_OPTS)}
            {S.srSel("Filter audit severity", f.severity, (severity) => filterBy({ severity }), SEV_OPTS)}
            {filtered.length > 0 &&
              (f.search || f.category !== "all" || f.severity !== "all") &&
              S.uiBtn(
                Ic.FilterX,
                "Clear filters",
                () => filterBy({ search: "", category: "all", severity: "all" }),
                "ghost-sm",
              )}
          </div>
        </S.FilterBar>

        {!filtered.length ? (
          emptyState()
        ) : (
          <>
            <div className="event-list">
              <table className="data-table event-table">
                <thead>
                  <tr>
                    <th className="event-col-toggle" aria-label="Expand" />
                    <th className="event-col-time">Time</th>
                    <th>Event</th>
                    <th className="event-col-actor">Actor</th>
                    <th>Target</th>
                    <th className="event-col-category">Category</th>
                    <th className="event-col-severity">Severity</th>
                  </tr>
                </thead>
                <tbody>
                  {visible.map((e) => {
                    const open = expanded === e.id;
                    const toggle = () => setExpanded(open ? null : e.id);
                    const nav = targetAction(e);
                    const label = eventLabel(e.action);
                    return (
                      <Fragment key={e.id}>
                        <tr
                          className={S.cx("event-row clickable-row", open && "row-expanded")}
                          onClick={() => !globalThis.getSelection?.()?.toString() && toggle()}
                        >
                          <td className="event-toggle">
                            <button
                              className="icon-button icon-button-small"
                              type="button"
                              aria-expanded={open}
                              aria-label={`${open ? "Collapse" : "Expand"} ${label}`}
                              onClick={(ev) => {
                                ev.stopPropagation();
                                toggle();
                              }}
                            >
                              {S.ico(Ic.ChevronRight, 14, S.cx("audit-caret", open && "audit-caret-open"))}
                            </button>
                          </td>
                          <td className="event-time" title={e.timestamp}>
                            {formatAuditTime(e.timestamp)}
                          </td>
                          <td className="event-name" title={e.action}>
                            <strong>{label}</strong>
                          </td>
                          <td className="event-actor" title={e.actor}>
                            {e.actor}
                          </td>
                          <td className="event-target monospace" title={e.target}>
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
                              e.target
                            )}
                          </td>
                          <td className="event-category">{titleCase(e.category)}</td>
                          <td className="event-severity">
                            <span className={`audit-severity audit-severity-${e.severity}`}>
                              <span className="audit-severity-dot" aria-hidden="true" />
                              {titleCase(e.severity)}
                            </span>
                          </td>
                        </tr>
                        {open && (
                          <tr className="event-detail-row">
                            <td colSpan={7}>
                              {S.kvList(
                                [
                                  ["What changed", e.detail || "No additional detail recorded."],
                                  ["Event name", <code key="action">{e.action}</code>],
                                  ["Actor", e.actor],
                                  ["Category", titleCase(e.category)],
                                  copyRow(`t-${e.id}`, "Target", e.target, "target"),
                                  e.sequence !== undefined && ["Event sequence", String(e.sequence)],
                                  !!e.requestId && copyRow(`r-${e.id}`, "Request ID", e.requestId, "request ID"),
                                  copyRow(`e-${e.id}`, "Event ID", e.id, "event ID"),
                                ],
                                "event-detail",
                              )}
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="table-footer">
              <span>
                {(offset + 1).toLocaleString()}-{(offset + visible.length).toLocaleString()} of{" "}
                {filtered.length.toLocaleString()}
              </span>
              {filtered.length > PAGE_SIZE &&
                S.pager(offset, PAGE_SIZE, filtered.length, (next) => patch({ offset: next }), { cls: "event-pages" })}
            </div>
          </>
        )}
      </S.Panel>
    </div>
  );
}
