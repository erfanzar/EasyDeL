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

import { ErrorCard } from "./ErrorCard";
import { copyTextToClipboard } from "../lib/clipboard";
import { enrichLogEntry, parseAnsiSegments, processLogEntries, type ProcessedLogRow } from "../lib/logFormat";
import type { LogEntry } from "../types";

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
  if (segments.length === 0) return null;
  if (
    segments.length === 1 &&
    !segments[0].color &&
    !segments[0].bg &&
    !segments[0].bold &&
    !segments[0].dim &&
    !segments[0].italic &&
    !segments[0].underline
  ) {
    return <>{segments[0].text}</>;
  }
  return (
    <>
      {segments.map((seg, idx) => {
        const hasStyle = Boolean(seg.color || seg.bg || seg.bold || seg.dim || seg.italic || seg.underline);
        if (!hasStyle) return <span key={idx}>{seg.text}</span>;
        return (
          <span
            key={idx}
            style={{
              color: seg.color,
              backgroundColor: seg.bg,
              fontWeight: seg.bold ? 600 : undefined,
              opacity: seg.dim ? 0.68 : undefined,
              fontStyle: seg.italic ? "italic" : undefined,
              textDecoration: seg.underline ? "underline" : undefined,
            }}
          >
            {seg.text}
          </span>
        );
      })}
    </>
  );
}

function formatLogTime(timestamp?: string): string {
  if (!timestamp) return "";
  if (timestamp.length >= 23 && (timestamp[10] === "T" || timestamp[10] === " ")) {
    return timestamp.slice(11, 23);
  }
  const timeMatch = /(\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)/.exec(timestamp);
  return timeMatch ? timeMatch[1] : timestamp.slice(0, 12);
}

function formatRanksSummary(ranks: string[]): string {
  if (ranks.length <= 1) return ranks[0] ?? "";
  return `${ranks.length} ranks`;
}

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

  // Reset per-workload filter expansion state on workload switch.
  useEffect(() => {
    setRankFilter("all");
    setExpandedRowIds(new Set());
  }, [workloadId]);

  const enriched = useMemo(() => entries.map(enrichLogEntry), [entries]);

  // Distinct ranks sorted numerically (`rank 0`, `rank 1`, ..., `rank 15`) with raw line counts.
  const rankOptions = useMemo(() => {
    const counts = new Map<string, { rank: string; num: number; count: number }>();
    for (const item of enriched) {
      if (!item.rank) continue;
      const existing = counts.get(item.rank);
      if (existing) existing.count += 1;
      else counts.set(item.rank, { rank: item.rank, num: item.rankNumber ?? Number.MAX_SAFE_INTEGER, count: 1 });
    }
    return [...counts.values()].sort((a, b) => a.num - b.num || a.rank.localeCompare(b.rank));
  }, [enriched]);

  // Level counts across the current rank filter for informative level badges.
  const levelCounts = useMemo(() => {
    const counts: Record<string, number> = { all: 0, DEBUG: 0, INFO: 0, WARN: 0, ERROR: 0 };
    for (const item of enriched) {
      if (rankFilter !== "all" && item.rank !== rankFilter) continue;
      counts.all += 1;
      if (item.level && item.level in counts) counts[item.level] += 1;
    }
    return counts;
  }, [enriched, rankFilter]);

  // Apply rank filter before deduping so selecting a specific rank shows only that rank's stream.
  const rankFiltered = useMemo(
    () => (rankFilter === "all" ? enriched : enriched.filter((item) => item.rank === rankFilter)),
    [enriched, rankFilter],
  );

  const processedRows = useMemo(
    () => processLogEntries(rankFiltered, { dedupe, collapseProgress }),
    [rankFiltered, dedupe, collapseProgress],
  );

  const visibleRows = useMemo(() => {
    const query = logQuery.trim().toLowerCase();
    return processedRows.filter((row) => {
      const { entry } = row;
      if (logLevel !== "all" && entry.level !== logLevel) return false;
      if (!query) return true;
      return (
        entry.plainText.toLowerCase().includes(query) ||
        (entry.component?.toLowerCase().includes(query) ?? false) ||
        (entry.rank?.toLowerCase().includes(query) ?? false) ||
        row.ranks.some((r) => r.toLowerCase().includes(query))
      );
    });
  }, [processedRows, logLevel, logQuery]);

  const rawInScope = rankFiltered.length;
  const collapsedCount = Math.max(0, rawInScope - processedRows.length);
  const hasMetadata = useMemo(
    () => visibleRows.some((r) => Boolean(r.entry.timestamp || r.entry.level || r.entry.rank || r.entry.component)),
    [visibleRows],
  );

  useEffect(() => {
    const element = streamRef.current;
    if (!following || !element || !pinnedRef.current) return;
    element.scrollTop = element.scrollHeight;
  }, [visibleRows, following]);

  const toggleExpandRow = (id: string) => {
    setExpandedRowIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const formatRowPlainText = (row: ProcessedLogRow) => {
    const parts = [
      row.entry.timestamp ? `[${row.entry.timestamp}]` : null,
      row.entry.level ?? null,
      row.ranks.length > 1 ? `[${row.ranks.join(", ")}]` : row.entry.rank ? `[${row.entry.rank}]` : null,
      row.entry.component ? `(${row.entry.component})` : null,
      row.entry.plainText,
    ].filter(Boolean);
    return parts.join(" ");
  };

  const copySingleRow = async (row: ProcessedLogRow) => {
    if (await copyTextToClipboard(formatRowPlainText(row))) {
      setCopiedId(row.id);
      globalThis.setTimeout(() => setCopiedId((cur) => (cur === row.id ? null : cur)), 1400);
    }
  };

  const copyVisibleLogs = async () => {
    const text = visibleRows.map(formatRowPlainText).join("\n");
    if (await copyTextToClipboard(text)) {
      setCopiedAll(true);
      globalThis.setTimeout(() => setCopiedAll(false), 1600);
    }
  };

  const downloadVisibleLogs = () => {
    const text = visibleRows.map(formatRowPlainText).join("\n");
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${workloadId}-logs.log`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const jumpToBottom = () => {
    const element = streamRef.current;
    if (!element) return;
    pinnedRef.current = true;
    element.scrollTop = element.scrollHeight;
    setShowJumpButton(false);
  };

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
            onChange={(event) => setLogQuery(event.target.value)}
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
          {LOG_LEVELS.map((level) => {
            const count = levelCounts[level] ?? 0;
            return (
              <button
                key={level}
                type="button"
                className={logLevel === level ? "segment-active" : ""}
                aria-pressed={logLevel === level}
                onClick={() => setLogLevel(level)}
              >
                {level === "all" ? "ALL" : level}
                {level !== "all" && count > 0 && <span className="log-level-count">{count}</span>}
              </button>
            );
          })}
        </div>

        {rankOptions.length > 1 && (
          <label className="select-field log-rank-select">
            <span className="sr-only">Filter by rank</span>
            <select
              aria-label="Filter by rank"
              value={rankFilter}
              onChange={(event) => setRankFilter(event.target.value)}
            >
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
          <button
            type="button"
            className={`log-toggle-chip${dedupe ? " log-toggle-chip-active" : ""}`}
            aria-pressed={dedupe}
            title="Merge identical lines across ranks and consecutive repeats"
            onClick={() => setDedupe((v) => !v)}
          >
            <Layers size={12} aria-hidden="true" />
            Dedupe
          </button>
          <button
            type="button"
            className={`log-toggle-chip${collapseProgress ? " log-toggle-chip-active" : ""}`}
            aria-pressed={collapseProgress}
            title="Collapse sequential tqdm progress bar ticks into the latest update"
            onClick={() => setCollapseProgress((v) => !v)}
          >
            <Sparkles size={12} aria-hidden="true" />
            Fold bars
          </button>
          <button
            type="button"
            className={`log-toggle-chip${wrapLines ? " log-toggle-chip-active" : ""}`}
            aria-pressed={wrapLines}
            title="Toggle line wrapping"
            onClick={() => setWrapLines((v) => !v)}
          >
            <WrapText size={12} aria-hidden="true" />
            Wrap
          </button>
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
                onClick={() => void copyVisibleLogs()}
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
          onScroll={(event) => {
            const element = event.currentTarget;
            const atBottom = element.scrollHeight - element.scrollTop - element.clientHeight < PIN_TO_BOTTOM_PX;
            pinnedRef.current = atBottom;
            setShowJumpButton(!atBottom && element.scrollHeight > element.clientHeight + 80);
          }}
        >
          {visibleRows.map((row) => {
            const { entry } = row;
            const isExpandable = row.mergedEntries.length > 1;
            const isExpanded = expandedRowIds.has(row.id);
            const isBare = !hasMetadata;
            const levelClass = entry.level ? ` log-${entry.level.toLowerCase()}` : "";
            const stderrClass = entry.stream === "stderr" ? " log-stderr" : "";
            const rankBadgeText = row.ranks.length > 1 ? formatRanksSummary(row.ranks) : (row.ranks[0] ?? "");
            return (
              <div className="log-row-group" key={row.id}>
                <div className={`log-line${levelClass}${stderrClass}${isBare ? " log-bare" : ""}`}>
                  {!isBare && (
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
                            {rankBadgeText}
                          </button>
                        ) : (
                          <span className="log-rank-text">{rankBadgeText}</span>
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
                      onClick={() => void copySingleRow(row)}
                    >
                      {copiedId === row.id ? (
                        <Check size={11} aria-hidden="true" />
                      ) : (
                        <Copy size={11} aria-hidden="true" />
                      )}
                    </button>
                  </div>
                </div>
                {isExpandable && isExpanded && (
                  <div className="log-expanded-group" role="region" aria-label="Collapsed log occurrences">
                    {row.mergedEntries.map((sub, idx) => (
                      <div className="log-expanded-item" key={`${sub.id}-${idx}`}>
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
          <button type="button" className="log-jump-bottom" onClick={jumpToBottom}>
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
              {rawInScope.toLocaleString()} raw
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
