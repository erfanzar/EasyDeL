// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import { Activity, Check, ChevronRight, Copy, Download, FilterX, Search, X } from "lucide-react";
import { Fragment, useMemo, useState } from "react";

import { EmptyState } from "../components/EmptyState";
import { StatusBadge } from "../components/StatusBadge";
import { copyTextToClipboard } from "../lib/clipboard";
import { formatDateTime } from "../lib/format";
import type { Section } from "../routing";
import type { AuditEvent } from "../types";

const AUDIT_PAGE_SIZE = 100;

function formatAuditTime(timestamp: string): string {
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) return formatDateTime(timestamp);
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(date);
}

interface AuditPageProps {
  events: AuditEvent[];
  onAction: (message: string) => void;
  onOpenWorkload?: (workloadId: string) => void;
  onNavigate?: (section: Section) => void;
}

export function AuditPage({ events, onAction, onOpenWorkload, onNavigate }: AuditPageProps) {
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("all");
  const [severity, setSeverity] = useState("all");
  const [expanded, setExpanded] = useState<string | null>(events[0]?.id ?? null);
  const [visibleLimit, setVisibleLimit] = useState(AUDIT_PAGE_SIZE);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const latestEvent = events.reduce<AuditEvent | undefined>(
    (latest, event) => (!latest || Date.parse(event.timestamp) > Date.parse(latest.timestamp) ? event : latest),
    undefined,
  );
  const latestSequence = events.reduce((latest, event) => Math.max(latest, event.sequence ?? 0), 0);

  const filtered = useMemo(() => {
    const query = search.trim().toLowerCase();
    return events.filter(
      (event) =>
        (!query ||
          event.action.toLowerCase().includes(query) ||
          event.actor.toLowerCase().includes(query) ||
          event.target.toLowerCase().includes(query) ||
          event.detail.toLowerCase().includes(query) ||
          event.id.toLowerCase().includes(query) ||
          (event.requestId ?? "").toLowerCase().includes(query) ||
          String(event.sequence ?? "").includes(query)) &&
        (category === "all" || event.category === category) &&
        (severity === "all" || event.severity === severity),
    );
  }, [category, events, search, severity]);

  const visibleEvents = useMemo(() => filtered.slice(0, visibleLimit), [filtered, visibleLimit]);

  const copyField = async (key: string, value: string, label: string) => {
    if (await copyTextToClipboard(value)) {
      setCopiedKey(key);
      onAction(`Copied ${label}`);
      globalThis.setTimeout(() => setCopiedKey((current) => (current === key ? null : current)), 1600);
    }
  };

  const exportEvents = () => {
    if (!filtered.length) return;
    const header = [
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
    const rows = filtered.map((event) => [
      event.timestamp,
      event.action,
      event.actor,
      event.target,
      event.category,
      event.severity,
      String(event.sequence ?? ""),
      event.requestId ?? "",
      event.detail,
    ]);
    const csv = [header, ...rows]
      .map((row) => row.map((value) => `"${value.replaceAll('"', '""')}"`).join(","))
      .join("\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "eyvan-audit-events.csv";
    anchor.click();
    URL.revokeObjectURL(url);
    onAction(`Exported ${filtered.length} audit events`);
  };

  const clearFilters = () => {
    setSearch("");
    setCategory("all");
    setSeverity("all");
    setVisibleLimit(AUDIT_PAGE_SIZE);
  };

  const renderTarget = (event: AuditEvent) => {
    if (event.category === "workload" && onOpenWorkload && event.target) {
      return (
        <button
          type="button"
          className="text-button monospace"
          onClick={(e) => {
            e.stopPropagation();
            onOpenWorkload(event.target);
          }}
        >
          {event.target}
        </button>
      );
    }
    if ((event.category === "policy" || event.category === "budget") && onNavigate) {
      return (
        <button
          type="button"
          className="text-button monospace"
          onClick={(e) => {
            e.stopPropagation();
            onNavigate("budgets");
          }}
        >
          {event.target}
        </button>
      );
    }
    if (event.category === "capacity" && onNavigate) {
      return (
        <button
          type="button"
          className="text-button monospace"
          onClick={(e) => {
            e.stopPropagation();
            onNavigate("fleet");
          }}
        >
          {event.target}
        </button>
      );
    }
    return <span className="monospace">{event.target}</span>;
  };

  return (
    <div className="page-stack">
      <section className="audit-integrity-strip">
        <span className="audit-integrity-icon" aria-hidden="true">
          <Activity size={16} />
        </span>
        <span>
          <strong>Audit event stream</strong>
          <small>
            {latestSequence ? `Latest sequence ${latestSequence.toLocaleString()}` : `${events.length} events returned`}
            {latestEvent ? ` · latest event ${formatDateTime(latestEvent.timestamp)}` : ""}
          </small>
        </span>
        <button
          className="button button-secondary"
          type="button"
          disabled={filtered.length === 0}
          onClick={exportEvents}
        >
          <Download size={14} aria-hidden="true" />
          Export CSV
        </button>
      </section>

      <section className="panel data-panel">
        <div className="table-toolbar">
          <div className="filter-group">
            <label className="search-field">
              <Search size={14} aria-hidden="true" />
              <span className="sr-only">Search audit events</span>
              <input
                type="search"
                placeholder="Search action, actor, target, detail, or request ID"
                value={search}
                onChange={(event) => {
                  setSearch(event.target.value);
                  setVisibleLimit(AUDIT_PAGE_SIZE);
                }}
              />
              {search && (
                <button
                  type="button"
                  className="search-clear"
                  aria-label="Clear audit search"
                  onClick={() => setSearch("")}
                >
                  <X size={12} aria-hidden="true" />
                </button>
              )}
            </label>
            <label className="select-field">
              <span className="sr-only">Filter audit category</span>
              <select
                value={category}
                onChange={(event) => {
                  setCategory(event.target.value);
                  setVisibleLimit(AUDIT_PAGE_SIZE);
                }}
              >
                <option value="all">All categories</option>
                <option value="workload">Workload</option>
                <option value="capacity">Capacity</option>
                <option value="policy">Policy</option>
                <option value="budget">Budget</option>
                <option value="system">System</option>
              </select>
            </label>
            <label className="select-field">
              <span className="sr-only">Filter audit severity</span>
              <select
                value={severity}
                onChange={(event) => {
                  setSeverity(event.target.value);
                  setVisibleLimit(AUDIT_PAGE_SIZE);
                }}
              >
                <option value="all">All severities</option>
                <option value="info">Info</option>
                <option value="success">Success</option>
                <option value="warning">Warning</option>
                <option value="critical">Critical</option>
              </select>
            </label>
            {(search || category !== "all" || severity !== "all") && (
              <button className="button button-ghost" type="button" onClick={clearFilters}>
                <FilterX size={14} aria-hidden="true" />
                Clear
              </button>
            )}
          </div>
          <span className="table-count">
            {filtered.length} of {events.length}
          </span>
        </div>

        {filtered.length === 0 ? (
          <EmptyState
            title={events.length ? "No audit events match" : "No audit events recorded yet"}
            detail={
              events.length
                ? "Change the filters to inspect another part of the decision history."
                : "Workload, capacity, policy, and budget actions will appear here as they happen."
            }
          />
        ) : (
          <div className="table-scroll">
            <table className="data-table audit-table">
              <thead>
                <tr>
                  <th aria-label="Expand" />
                  <th>Timestamp</th>
                  <th>Action</th>
                  <th>Actor</th>
                  <th>Target</th>
                  <th>Category</th>
                  <th>Severity</th>
                </tr>
              </thead>
              <tbody>
                {visibleEvents.map((event) => {
                  const isOpen = expanded === event.id;
                  return (
                    <Fragment key={event.id}>
                      <tr
                        className={`clickable-row${isOpen ? " row-expanded" : ""}`}
                        onClick={() => {
                          if (globalThis.getSelection?.()?.toString()) return;
                          setExpanded(isOpen ? null : event.id);
                        }}
                      >
                        <td>
                          <button
                            className="icon-button icon-button-small"
                            type="button"
                            aria-expanded={isOpen}
                            aria-label={`${isOpen ? "Collapse" : "Expand"} ${event.action}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              setExpanded(isOpen ? null : event.id);
                            }}
                          >
                            <ChevronRight
                              className={`audit-caret${isOpen ? " audit-caret-open" : ""}`}
                              size={14}
                            />
                          </button>
                        </td>
                        <td className="nowrap numeric" style={{ textAlign: "left" }} title={event.timestamp}>
                          {formatAuditTime(event.timestamp)}
                        </td>
                        <td>
                          <strong className="monospace action-name">{event.action}</strong>
                        </td>
                        <td>{event.actor}</td>
                        <td className="monospace">{renderTarget(event)}</td>
                        <td>
                          <StatusBadge value={event.category} dot={false} />
                        </td>
                        <td>
                          <StatusBadge value={event.severity} tone={event.severity} />
                        </td>
                      </tr>
                      {isOpen && (
                        <tr className="audit-detail-row">
                          <td />
                          <td colSpan={6}>
                            <div className="audit-detail">
                              <div>
                                <small>Decision detail</small>
                                <p>{event.detail || "No additional detail recorded."}</p>
                              </div>
                              <div>
                                <small>Target</small>
                                <span className="inline-meta-row">
                                  <code>{event.target}</code>
                                  <button
                                    type="button"
                                    className="icon-button icon-button-small"
                                    aria-label="Copy target"
                                    title="Copy target"
                                    onClick={() => void copyField(`t-${event.id}`, event.target, "target")}
                                  >
                                    {copiedKey === `t-${event.id}` ? <Check size={11} /> : <Copy size={11} />}
                                  </button>
                                </span>
                              </div>
                              {event.sequence !== undefined && (
                                <div>
                                  <small>Event sequence</small>
                                  <code>{event.sequence}</code>
                                </div>
                              )}
                              {event.requestId && (
                                <div>
                                  <small>Request ID</small>
                                  <span className="inline-meta-row">
                                    <code>{event.requestId}</code>
                                    <button
                                      type="button"
                                      className="icon-button icon-button-small"
                                      aria-label="Copy request ID"
                                      title="Copy request ID"
                                      onClick={() =>
                                        void copyField(`r-${event.id}`, event.requestId!, "request ID")
                                      }
                                    >
                                      {copiedKey === `r-${event.id}` ? <Check size={11} /> : <Copy size={11} />}
                                    </button>
                                  </span>
                                </div>
                              )}
                              <div>
                                <small>Event ID</small>
                                <span className="inline-meta-row">
                                  <code>{event.id}</code>
                                  <button
                                    type="button"
                                    className="icon-button icon-button-small"
                                    aria-label="Copy event ID"
                                    title="Copy event ID"
                                    onClick={() => void copyField(`e-${event.id}`, event.id, "event ID")}
                                  >
                                    {copiedKey === `e-${event.id}` ? <Check size={11} /> : <Copy size={11} />}
                                  </button>
                                </span>
                              </div>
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
        )}
        <div className="table-footer">
          <span>
            Showing {visibleEvents.length} of {filtered.length} matching events
          </span>
          {visibleEvents.length < filtered.length ? (
            <button
              type="button"
              className="button button-ghost"
              onClick={() => setVisibleLimit((current) => current + AUDIT_PAGE_SIZE)}
            >
              Show {Math.min(AUDIT_PAGE_SIZE, filtered.length - visibleEvents.length)} more
            </button>
          ) : (
            <span>Ordered event history returned by Eyvan</span>
          )}
        </div>
      </section>
    </div>
  );
}
