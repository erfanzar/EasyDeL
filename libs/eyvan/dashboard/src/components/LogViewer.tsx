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
  Sparkles,
  WrapText,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { useCopyFeedback } from "../lib/clipboard";
import { downloadTextFile } from "../lib/format";
import { enrichLogEntry, parseAnsiSegments, processLogEntries, type ProcessedLogRow } from "../lib/logFormat";
import type { LogEntry } from "../types";
import * as U from "./ui";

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
  /** Set when the snapshot request failed, so an outage does not look like a quiet job. */
  loadError?: string;
  onRetryLoad?: () => void;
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

const formatLogTime = (ts?: string) =>
  !ts
    ? ""
    : ts.length >= 23 && (ts[10] === "T" || ts[10] === " ")
      ? ts.slice(11, 23)
      : (/(\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)/.exec(ts)?.[1] ?? ts.slice(0, 12));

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
  loadError,
  onRetryLoad,
}: LogViewerProps) {
  const [st, patch] = U.usePatch({
    q: "",
    level: "all" as (typeof LOG_LEVELS)[number],
    rank: "all",
    dedupe: true,
    collapseProgress: true,
    wrapLines: true,
    showJump: false,
  });
  const [expandedRowIds, setExpandedRowIds] = useState<Set<string>>(() => new Set());
  const { copiedKey, copy } = useCopyFeedback(1500);
  const streamRef = useRef<HTMLDivElement | null>(null);
  const pinnedRef = useRef(true);

  useEffect(() => {
    patch({ rank: "all" });
    setExpandedRowIds(new Set());
  }, [workloadId, patch]);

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
    () => (st.rank === "all" ? enriched : enriched.filter((i) => i.rank === st.rank)),
    [enriched, st.rank],
  );
  const levelCounts = useMemo(() => {
    const counts: Record<string, number> = { all: rankFiltered.length, DEBUG: 0, INFO: 0, WARN: 0, ERROR: 0 };
    for (const item of rankFiltered) if (item.level && item.level in counts) counts[item.level] += 1;
    return counts;
  }, [rankFiltered]);
  const processedRows = useMemo(
    () => processLogEntries(rankFiltered, { dedupe: st.dedupe, collapseProgress: st.collapseProgress }),
    [rankFiltered, st.dedupe, st.collapseProgress],
  );
  const visibleRows = useMemo(() => {
    const q = st.q.trim().toLowerCase();
    return processedRows.filter((row) => {
      const { entry } = row;
      if (st.level !== "all" && entry.level !== st.level) return false;
      return (
        !q ||
        entry.plainText.toLowerCase().includes(q) ||
        (entry.component?.toLowerCase().includes(q) ?? false) ||
        (entry.rank?.toLowerCase().includes(q) ?? false) ||
        row.ranks.some((r) => r.toLowerCase().includes(q))
      );
    });
  }, [processedRows, st.level, st.q]);

  const collapsedCount = Math.max(0, rankFiltered.length - processedRows.length);
  const hasMetadata = useMemo(
    () => visibleRows.some((r) => Boolean(r.entry.timestamp || r.entry.level || r.entry.rank || r.entry.component)),
    [visibleRows],
  );

  useEffect(() => {
    const el = streamRef.current;
    if (following && el && pinnedRef.current) el.scrollTop = el.scrollHeight;
  }, [visibleRows, following]);

  const toggleExpand = (id: string) => setExpandedRowIds((prev) => U.toggleSet(prev, id));
  const downloadVisibleLogs = () =>
    downloadTextFile(`${workloadId}-logs.log`, visibleRows.map(formatRowPlainText).join("\n"));

  const toggles = [
    ["dedupe", st.dedupe, Layers, "Dedupe", "Merge identical lines across ranks and consecutive repeats"],
    [
      "collapseProgress",
      st.collapseProgress,
      Sparkles,
      "Fold bars",
      "Collapse sequential tqdm progress bar ticks into the latest update",
    ],
    ["wrapLines", st.wrapLines, WrapText, "Wrap", "Toggle line wrapping"],
  ] as const;
  const hasActiveFilters = Boolean(st.q.trim() || st.level !== "all" || st.rank !== "all");
  const copiedAll = copiedKey === "__all__";

  return (
    <section className="panel logs-panel">
      <div className="table-toolbar log-toolbar">
        {U.clearSearch(
          st.q,
          (q) => patch({ q }),
          "Search logs",
          "Clear log search",
          "Search log output, component, or rank…",
          "search-field log-search-field",
          14,
        )}

        {U.segmented(
          "Filter log level",
          st.level,
          (level) => patch({ level }),
          LOG_LEVELS.map((l) => [
            l,
            <>
              {l === "all" ? "All" : l}
              {l !== "all" && levelCounts[l] > 0 && <span className="log-level-count">{levelCounts[l]}</span>}
            </>,
          ]),
          { cls: "segmented segmented-mono" },
        )}

        {rankOptions.length > 1 &&
          U.sel(
            "Filter by rank",
            st.rank,
            (rank) => patch({ rank }),
            [
              ["all", `All ranks (${rankOptions.length})`],
              ...rankOptions.map((i) => [i.rank, `${i.rank} (${i.count})`] as const),
            ],
            { cls: "select-field log-rank-select", sr: true },
          )}

        <div className="log-toolbar-toggles" role="group" aria-label="Log view options">
          {toggles.map(([key, active, icon, label, title]) =>
            U.rb(label, () => patch({ [key]: !active }), `log-toggle-chip${active ? " log-toggle-chip-active" : ""}`, {
              key: label,
              icon,
              pressed: active,
              title,
            }),
          )}
        </div>

        <span className="spacer" />

        <div className="log-toolbar-actions">
          {visibleRows.length > 0 && (
            <>
              {U.btn(null, () => void copy(visibleRows.map(formatRowPlainText).join("\n"), "__all__"), {
                v: "i",
                cls: "icon-button-bordered",
                icon: copiedAll ? Check : Copy,
                size: 13,
                aria: "Copy visible logs",
                title: copiedAll ? "Copied!" : "Copy visible logs",
              })}
              {U.btn(null, downloadVisibleLogs, {
                v: "i",
                cls: "icon-button-bordered",
                icon: Download,
                size: 13,
                aria: "Download logs",
                title: "Download visible logs (.log)",
              })}
            </>
          )}
          {following && (
            <span className={connected ? "log-follow-state log-follow-live" : "log-follow-state"}>
              {connected ? "Live" : "Reconnecting…"}
            </span>
          )}
          {followAvailable &&
            U.btn(following ? "Stop following" : "Follow", onToggleFollow, {
              v: following ? "s" : "p",
              icon: following ? Pause : Play,
              size: 13,
              pressed: following,
              title: following
                ? "Stop following and show the snapshot fetched with this page"
                : "Stream this workload's output as it is produced",
            })}
        </div>
      </div>

      {!following &&
        U.errCard(loadError, "Couldn't load logs", { title: "Couldn't load logs", wrap: true, retry: onRetryLoad })}
      {U.errCard(followError, "Log stream interrupted", { wrap: true })}
      {attemptNotice && (
        <div className="log-notice">
          <AlertTriangle size={14} aria-hidden="true" />
          {attemptNotice}
        </div>
      )}
      {following && droppedCount > 0 && (
        <div className="log-notice">
          Showing the last {bufferLimit.toLocaleString()} lines. {droppedCount.toLocaleString()} earlier lines dropped
          from this view.
        </div>
      )}

      <div className="log-stream-wrap">
        <div
          className={`log-stream${st.wrapLines ? "" : " log-stream-nowrap"}`}
          role="log"
          aria-label="Workload logs"
          ref={streamRef}
          onScroll={(e) => {
            const el = e.currentTarget;
            const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < PIN_TO_BOTTOM_PX;
            pinnedRef.current = atBottom;
            patch({ showJump: !atBottom && el.scrollHeight > el.clientHeight + 80 });
          }}
        >
          {visibleRows.map((row) => {
            const { entry } = row;
            const expanded = expandedRowIds.has(row.id);
            const rankBadge = row.ranks.length > 1 ? `${row.ranks.length} ranks` : (row.ranks[0] ?? "");
            const copied = copiedKey === row.id;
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
                          U.rb(rankBadge, () => toggleExpand(row.id), "log-dedupe-pill", {
                            icon: expanded ? ChevronDown : ChevronRight,
                            size: 10,
                            expanded,
                            title: `Identical on ${row.ranks.join(", ")} - click to inspect`,
                          })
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
                    {row.count > 1 &&
                      row.ranks.length <= 1 &&
                      U.rb(`×${row.count}`, () => toggleExpand(row.id), "log-repeat-pill", {
                        expanded,
                        title: `Repeated ${row.count} times - click to inspect`,
                      })}
                    {row.progressUpdates > 1 &&
                      U.rb(`${row.progressUpdates} updates`, () => toggleExpand(row.id), "log-repeat-pill", {
                        expanded,
                        title: `${row.progressUpdates} progress updates collapsed - click to inspect`,
                      })}
                    {U.rb(null, () => void copy(formatRowPlainText(row), row.id), "log-copy-row", {
                      icon: copied ? Check : Copy,
                      size: 11,
                      aria: "Copy log line",
                      title: copied ? "Copied" : "Copy line",
                    })}
                  </div>
                </div>
                {row.mergedEntries.length > 1 && expanded && (
                  <div className="log-expanded-group" role="region" aria-label="Collapsed log occurrences">
                    {row.mergedEntries.map((sub, i) => (
                      <div className="log-expanded-item" key={`${sub.id}-${i}`}>
                        <time>{formatLogTime(sub.timestamp)}</time>
                        <span className="log-expanded-rank">{sub.rank ?? "-"}</span>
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
                  ? loadError
                    ? "Logs are unavailable until they load."
                    : "No log output captured yet."
                  : "No log entries match this filter."}
              {hasActiveFilters &&
                entries.length > 0 &&
                U.btn("Clear log filters", () => patch({ q: "", level: "all", rank: "all" }), { v: "g" })}
            </div>
          )}
        </div>
        {st.showJump &&
          U.rb(
            "Jump to latest",
            () => {
              if (!streamRef.current) return;
              pinnedRef.current = true;
              streamRef.current.scrollTop = streamRef.current.scrollHeight;
              patch({ showJump: false });
            },
            "log-jump-bottom",
            { icon: ArrowDownToLine },
          )}
      </div>

      <div className="log-footer">
        <span className="log-footer-counts">
          <span>{U.plural(visibleRows.length, "line")} in view</span>
          {collapsedCount > 0 && (
            <span>
              <strong className="log-footer-em">{collapsedCount.toLocaleString()}</strong> repeats and progress bars
              folded from {rankFiltered.length.toLocaleString()} raw lines
            </span>
          )}
        </span>
        {following ? (
          <span>Buffer holds the last {bufferLimit.toLocaleString()} lines of this attempt</span>
        ) : followAvailable && !loadError ? (
          <span>Showing the snapshot from page load. Choose Follow to stream live output.</span>
        ) : null}
      </div>
    </section>
  );
}
