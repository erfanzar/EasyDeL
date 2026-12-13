// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

import {
  AlertTriangle,
  ArrowDownToLine,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Layers,
  Pause,
  Play,
  Search,
  Sparkles,
  WrapText,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { copyTextToClipboard } from "../lib/clipboard";
import { enrichLogEntry, parseAnsiSegments, processLogEntries, type ProcessedLogRow } from "../lib/logFormat";
import type { LogEntry } from "../types";
import { ErrorCard } from "./ErrorCard";

const LOG_LEVELS = ["all", "DEBUG", "INFO", "WARN", "ERROR"] as const;
const PIN_TO_BOTTOM_PX = 48;

export interface LogViewerProps {
  entries: LogEntry[];
  workloadId: string;
  following: boolean;
  connected: boolean;
  followAvailable: boolean;
  onToggleFollow: () => void;
  followError: string | null;
  attemptNotice: string | null;
  droppedCount: number;
  bufferLimit: number;
}

function AnsiMessage({ text }: { text: string }) {
  const segments = useMemo(() => parseAnsiSegments(text), [text]);
  if (!segments.length) return null;
  const styled = (s: (typeof segments)[number]) =>
    Boolean(s.color || s.bg || s.bold || s.dim || s.italic || s.underline);
  if (segments.length === 1 && !styled(segments[0])) return <>{segments[0].text}</>;
  return (
    <>
      {segments.map((s, i) =>
        styled(s) ? (
          <span
            key={i}
            style={{
              color: s.color,
              backgroundColor: s.bg,
              fontWeight: s.bold ? 600 : undefined,
              opacity: s.dim ? 0.68 : undefined,
              fontStyle: s.italic ? "italic" : undefined,
              textDecoration: s.underline ? "underline" : undefined,
            }}
          >
            {s.text}
          </span>
        ) : (
          <span key={i}>{s.text}</span>
        ),
      )}
    </>
  );
}

function formatLogTime(ts?: string): string {
  if (!ts) return "";
  if (ts.length >= 23 && (ts[10] === "T" || ts[10] === " ")) return ts.slice(11, 23);
  return /(\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)/.exec(ts)?.[1] ?? ts.slice(0, 12);
}

const formatRowPlainText = (row: ProcessedLogRow) =>
  [
    row.entry.timestamp ? `[${row.entry.timestamp}]` : null,
    row.entry.level ?? null,
    row.ranks.length > 1 ? `[${row.ranks.join(", ")}]` : row.entry.rank ? `[${row.entry.rank}]` : null,
    row.entry.component ? `(${row.entry.component})` : null,
    row.entry.plainText,
  ]
    .filter(Boolean)
    .join(" ");

export function LogViewer({
  entries,
  workloadId,
  following,
  connected,
  followAvailable,
  onToggleFollow,
  followError,
  attemptNotice,
  droppedCount,
  bufferLimit,
}: LogViewerProps) {
  const [logQuery, setLogQuery] = useState("");
  const [logLevel, setLogLevel] = useState<(typeof LOG_LEVELS)[number]>("all");
  const [rankFilter, setRankFilter] = useState("all");
  const [dedupe, setDedupe] = useState(true);
  const [collapseProgress, setCollapseProgress] = useState(true);
  const [wrapLines, setWrapLines] = useState(true);
  const [expandedRowIds, setExpandedRowIds] = useState<Set<string>>(() => new Set());
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [copiedAll, setCopiedAll] = useState(false);
  const [showJumpButton, setShowJumpButton] = useState(false);

  const streamRef = useRef<HTMLDivElement | null>(null);
  const pinnedRef = useRef(true);

  useEffect(() => {
    setRankFilter("all");
    setExpandedRowIds(new Set());
  }, [workloadId]);

  const enriched = useMemo(() => entries.map(enrichLogEntry), [entries]);

  const rankOptions = useMemo(() => {
    const counts = new Map<string, { rank: string; num: number; count: number }>();
    for (const item of enriched) {
      if (!item.rank) continue;
      const cur = counts.get(item.rank);
      if (cur) cur.count += 1;
      else counts.set(item.rank, { rank: item.rank, num: item.rankNumber ?? Number.MAX_SAFE_INTEGER, count: 1 });
    }
    return [...counts.values()].sort((a, b) => a.num - b.num || a.rank.localeCompare(b.rank));
  }, [enriched]);

  const rankFiltered = useMemo(
    () => (rankFilter === "all" ? enriched : enriched.filter((i) => i.rank === rankFilter)),
    [enriched, rankFilter],
  );

  const levelCounts = useMemo(() => {
    const counts: Record<string, number> = { all: rankFiltered.length, DEBUG: 0, INFO: 0, WARN: 0, ERROR: 0 };
    for (const item of rankFiltered) if (item.level && item.level in counts) counts[item.level] += 1;
    return counts;
  }, [rankFiltered]);

  const processedRows = useMemo(
    () => processLogEntries(rankFiltered, { dedupe, collapseProgress }),
    [rankFiltered, dedupe, collapseProgress],
  );

  const visibleRows = useMemo(() => {
    const q = logQuery.trim().toLowerCase();
    return processedRows.filter((row) => {
      const { entry } = row;
      if (logLevel !== "all" && entry.level !== logLevel) return false;
      if (!q) return true;
      return (
        entry.plainText.toLowerCase().includes(q) ||
        (entry.component?.toLowerCase().includes(q) ?? false) ||
        (entry.rank?.toLowerCase().includes(q) ?? false) ||
        row.ranks.some((r) => r.toLowerCase().includes(q))
      );
    });
  }, [processedRows, logLevel, logQuery]);

  const collapsedCount = Math.max(0, rankFiltered.length - processedRows.length);
  const hasMetadata = useMemo(
    () => visibleRows.some((r) => Boolean(r.entry.timestamp || r.entry.level || r.entry.rank || r.entry.component)),
    [visibleRows],
  );

  useEffect(() => {
    const el = streamRef.current;
    if (following && el && pinnedRef.current) el.scrollTop = el.scrollHeight;
  }, [visibleRows, following]);

  const toggleExpandRow = (id: string) =>
    setExpandedRowIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  const downloadVisibleLogs = () => {
    const url = URL.createObjectURL(
      new Blob([visibleRows.map(formatRowPlainText).join("\n")], { type: "text/plain;charset=utf-8" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = `${workloadId}-logs.log`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const toggles = [
    {
      active: dedupe,
      set: () => setDedupe((v) => !v),
      icon: Layers,
      label: "Dedupe",
      title: "Merge identical lines across ranks and consecutive repeats",
    },
    {
      active: collapseProgress,
      set: () => setCollapseProgress((v) => !v),
      icon: Sparkles,
      label: "Fold bars",
      title: "Collapse sequential tqdm progress bar ticks into the latest update",
    },
    {
      active: wrapLines,
      set: () => setWrapLines((v) => !v),
      icon: WrapText,
      label: "Wrap",
      title: "Toggle line wrapping",
    },
  ];
  const hasActiveFilters = Boolean(logQuery.trim() || logLevel !== "all" || rankFilter !== "all");

  return (
    <section className="panel logs-panel">
      <div className="table-toolbar log-toolbar">
        <label className="search-field log-search-field">
          <Search size={14} aria-hidden="true" />
          <span className="sr-only">Search logs</span>
          <input
            type="search"
            placeholder="Search log output, component, or rank…"
            value={logQuery}
            onChange={(e) => setLogQuery(e.target.value)}
          />
          {logQuery && (
            <button
              type="button"
              className="search-clear"
              aria-label="Clear log search"
              onClick={() => setLogQuery("")}
            >
              <X size={12} aria-hidden="true" />
            </button>
          )}
        </label>

        <div className="segmented segmented-mono" role="group" aria-label="Filter log level">
          {LOG_LEVELS.map((level) => (
            <button
              key={level}
              type="button"
              className={logLevel === level ? "segment-active" : ""}
              aria-pressed={logLevel === level}
              onClick={() => setLogLevel(level)}
            >
              {level === "all" ? "ALL" : level}
              {level !== "all" && levelCounts[level] > 0 && (
                <span className="log-level-count">{levelCounts[level]}</span>
              )}
            </button>
          ))}
        </div>

        {rankOptions.length > 1 && (
          <label className="select-field log-rank-select">
            <span className="sr-only">Filter by rank</span>
            <select aria-label="Filter by rank" value={rankFilter} onChange={(e) => setRankFilter(e.target.value)}>
              <option value="all">All ranks ({rankOptions.length})</option>
              {rankOptions.map((item) => (
                <option key={item.rank} value={item.rank}>
                  {item.rank} ({item.count})
                </option>
              ))}
            </select>
          </label>
        )}

        <div className="log-toolbar-toggles" role="group" aria-label="Log view options">
          {toggles.map(({ active, set, icon: Icon, label, title }) => (
            <button
              key={label}
              type="button"
              className={`log-toggle-chip${active ? " log-toggle-chip-active" : ""}`}
              aria-pressed={active}
              title={title}
              onClick={set}
            >
              <Icon size={12} aria-hidden="true" />
              {label}
            </button>
          ))}
        </div>

        <span className="spacer" />

        <div className="log-toolbar-actions">
          {visibleRows.length > 0 && (
            <>
              <button
                type="button"
                className="icon-button icon-button-bordered"
                aria-label="Copy visible logs"
                title={copiedAll ? "Copied!" : "Copy visible logs"}
                onClick={() =>
                  void copyTextToClipboard(visibleRows.map(formatRowPlainText).join("\n")).then((ok) => {
                    if (!ok) return;
                    setCopiedAll(true);
                    globalThis.setTimeout(() => setCopiedAll(false), 1600);
                  })
                }
              >
                {copiedAll ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
              </button>
              <button
                type="button"
                className="icon-button icon-button-bordered"
                aria-label="Download logs"
                title="Download visible logs (.log)"
                onClick={downloadVisibleLogs}
              >
                <Download size={13} aria-hidden="true" />
              </button>
            </>
          )}
          {following && (
            <span className={connected ? "log-follow-state log-follow-live" : "log-follow-state"}>
              {connected ? "Live" : "Reconnecting…"}
            </span>
          )}
          {followAvailable && (
            <button
              className={following ? "button button-secondary" : "button button-primary"}
              type="button"
              aria-pressed={following}
              onClick={onToggleFollow}
              title={
                following
                  ? "Stop following and show the snapshot fetched with this page"
                  : "Stream this workload's output as it is produced"
              }
            >
              {following ? <Pause size={13} aria-hidden="true" /> : <Play size={13} aria-hidden="true" />}
              {following ? "Stop following" : "Follow"}
            </button>
          )}
        </div>
      </div>

      {followError && (
        <div className="panel-alert-wrap">
          <ErrorCard compact error={followError} context={{ fallbackTitle: "Log stream interrupted" }} />
        </div>
      )}
      {attemptNotice && (
        <div className="log-notice">
          <AlertTriangle size={14} aria-hidden="true" />
          {attemptNotice}
        </div>
      )}
      {following && droppedCount > 0 && (
        <div className="log-notice">
          Showing the last {bufferLimit.toLocaleString()} lines · {droppedCount.toLocaleString()} earlier lines dropped
          from this view
        </div>
      )}

      <div className="log-stream-wrap">
        <div
          className={`log-stream${wrapLines ? "" : " log-stream-nowrap"}`}
          role="log"
          aria-label="Workload logs"
          ref={streamRef}
          onScroll={(e) => {
            const el = e.currentTarget;
            const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < PIN_TO_BOTTOM_PX;
            pinnedRef.current = atBottom;
            setShowJumpButton(!atBottom && el.scrollHeight > el.clientHeight + 80);
          }}
        >
          {visibleRows.map((row) => {
            const { entry } = row;
            const isExpanded = expandedRowIds.has(row.id);
            const rankBadge = row.ranks.length > 1 ? `${row.ranks.length} ranks` : (row.ranks[0] ?? "");
            return (
              <div className="log-row-group" key={row.id}>
                <div
                  className={`log-line${entry.level ? ` log-${entry.level.toLowerCase()}` : ""}${entry.stream === "stderr" ? " log-stderr" : ""}${!hasMetadata ? " log-bare" : ""}`}
                >
                  {hasMetadata && (
                    <>
                      <time title={entry.timestamp ?? undefined}>{formatLogTime(entry.timestamp)}</time>
                      <span className="log-level-cell">
                        {entry.level ? (
                          <span className={`log-level-pill log-level-${entry.level.toLowerCase()}`}>{entry.level}</span>
                        ) : entry.progress ? (
                          <span className="log-level-pill log-level-prog">PROG</span>
                        ) : (
                          <span className="log-level-empty">·</span>
                        )}
                      </span>
                      <span className="log-source" title={row.ranks.join(", ") || undefined}>
                        {row.ranks.length > 1 ? (
                          <button
                            type="button"
                            className="log-dedupe-pill"
                            aria-expanded={isExpanded}
                            title={`Identical on ${row.ranks.join(", ")} — click to inspect`}
                            onClick={() => toggleExpandRow(row.id)}
                          >
                            {isExpanded ? (
                              <ChevronDown size={10} aria-hidden="true" />
                            ) : (
                              <ChevronRight size={10} aria-hidden="true" />
                            )}
                            {rankBadge}
                          </button>
                        ) : (
                          <span className="log-rank-text">{rankBadge}</span>
                        )}
                      </span>
                    </>
                  )}
                  <div className="log-message-cell">
                    {entry.component && <span className="log-component-pill">{entry.component}</span>}
                    {entry.progress ? (
                      <div className="log-progress-inline">
                        <span className="log-progress-label">{entry.progress.label}</span>
                        <span className="log-progress-track" aria-hidden="true">
                          <span className="log-progress-fill" style={{ width: `${entry.progress.percent}%` }} />
                        </span>
                        <span className="log-progress-pct">{entry.progress.percent}%</span>
                        {entry.progress.detail && <span className="log-progress-detail">{entry.progress.detail}</span>}
                      </div>
                    ) : (
                      <code>
                        <AnsiMessage text={entry.displayText} />
                      </code>
                    )}
                    {row.count > 1 && row.ranks.length <= 1 && (
                      <button
                        type="button"
                        className="log-repeat-pill"
                        aria-expanded={isExpanded}
                        title={`Repeated ${row.count} times — click to inspect`}
                        onClick={() => toggleExpandRow(row.id)}
                      >
                        ×{row.count}
                      </button>
                    )}
                    {row.progressUpdates > 1 && (
                      <button
                        type="button"
                        className="log-repeat-pill"
                        aria-expanded={isExpanded}
                        title={`${row.progressUpdates} progress updates collapsed — click to inspect`}
                        onClick={() => toggleExpandRow(row.id)}
                      >
                        {row.progressUpdates} updates
                      </button>
                    )}
                    <button
                      type="button"
                      className="log-copy-row"
                      aria-label="Copy log line"
                      title={copiedId === row.id ? "Copied" : "Copy line"}
                      onClick={() =>
                        void copyTextToClipboard(formatRowPlainText(row)).then((ok) => {
                          if (!ok) return;
                          setCopiedId(row.id);
                          globalThis.setTimeout(() => setCopiedId((cur) => (cur === row.id ? null : cur)), 1400);
                        })
                      }
                    >
                      {copiedId === row.id ? (
                        <Check size={11} aria-hidden="true" />
                      ) : (
                        <Copy size={11} aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </div>
                {row.mergedEntries.length > 1 && isExpanded && (
                  <div className="log-expanded-group" role="region" aria-label="Collapsed log occurrences">
                    {row.mergedEntries.map((sub, i) => (
                      <div className="log-expanded-item" key={`${sub.id}-${i}`}>
                        <time>{formatLogTime(sub.timestamp)}</time>
                        <span className="log-expanded-rank">{sub.rank ?? "—"}</span>
                        <code>{sub.plainText}</code>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
          {visibleRows.length === 0 && (
            <div className="log-empty">
              {following && entries.length === 0
                ? connected
                  ? "Following. This attempt has not printed anything yet."
                  : "Connecting to the log stream…"
                : entries.length === 0
                  ? "No log output captured yet."
                  : "No log entries match this filter."}
              {hasActiveFilters && entries.length > 0 && (
                <button
                  type="button"
                  className="button button-ghost"
                  onClick={() => {
                    setLogQuery("");
                    setLogLevel("all");
                    setRankFilter("all");
                  }}
                >
                  Clear log filters
                </button>
              )}
            </div>
          )}
        </div>
        {showJumpButton && (
          <button
            type="button"
            className="log-jump-bottom"
            onClick={() => {
              if (!streamRef.current) return;
              pinnedRef.current = true;
              streamRef.current.scrollTop = streamRef.current.scrollHeight;
              setShowJumpButton(false);
            }}
          >
            <ArrowDownToLine size={12} aria-hidden="true" />
            Jump to latest
          </button>
        )}
      </div>

      <div className="log-footer">
        <span>
          {visibleRows.length.toLocaleString()} {visibleRows.length === 1 ? "line" : "lines"} in view
          {collapsedCount > 0 && (
            <>
              {" "}
              · <strong className="log-footer-em">{collapsedCount.toLocaleString()}</strong> duplicates/bars folded from{" "}
              {rankFiltered.length.toLocaleString()} raw
            </>
          )}
        </span>
        {following ? (
          <span>Buffer holds the last {bufferLimit.toLocaleString()} lines of this attempt</span>
        ) : followAvailable ? (
          <span>Snapshot tail · click Follow for live streaming output</span>
        ) : null}
      </div>
    </section>
  );
}
